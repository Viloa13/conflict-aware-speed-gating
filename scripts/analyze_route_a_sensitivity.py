"""Compile paired task outcomes, queue burdens and the gate sensitivity tables."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
import gzip
from itertools import zip_longest
import json
from pathlib import Path
import random

import numpy as np

from scripts.analyze_route_a_c1 import EPS, command_steps, frames_at, read_json
from scripts.run_route_a_sensitivity import GATES, LEVELS, METHODS, SEEDS
from scripts.run_route_a_validation import ASSETS
from src.src_ctde.admission_execution_audit import execution_audit
from src.src_ctde.admission_mechanisms import emergency_events, phase
from src.src_ctde.intersection_admission_study import DT, RoadModel


def task_row(job):
    root, batch, seed, method = job
    folder = root / "runs" / str(seed) / method
    task = read_json(root / "tasks" / f"{seed}.json")
    r = read_json(folder / "result.json")
    assert (r["seed"], r["method"]) == (seed, method)
    frames = frames_at(folder)
    params = r["vehicle_parameters"]
    plans = {v["id"]: v["type"] for v in task["vehicles"]}
    assert all(p["type"] == plans[v] for v, p in params.items())
    counts = Counter(plans.values())
    road = RoadModel.read(ASSETS / "l2a.net.xml")
    queue = Counter()
    # States describe the interval up to the next step. At insertion the initial
    # unobserved fraction is running time. The terminal state has no exposure.
    for frame in frames[:-1]:
        for v, state in frame["vehicles"].items():
            if state[0] in road.incoming and state[2] <= 0.5:
                region = phase(state, road)
                queue[plans[v], region] += 1
    events = emergency_events(frames, params)
    vehicles = execution_audit(frames, params, seed, method)["vehicles"]
    cavs = [v for v in vehicles if v["type"] == "cav"]
    changed, active = 0, 0
    altered_vehicles = set()
    for v, _, closed, _, _, delta, _, _ in command_steps(frames, road):
        active += int(closed)
        if delta < -EPS:
            changed += 1
            altered_vehicles.add(v)
    # In these controllers an active speed gate/moderation is always on an approach.
    assert abs(active * DT - sum(v["gate_s"] for v in r["entry_exit"].values())) < 1e-6
    zone, threshold = GATES.get(batch, (15, 1.5))
    level = int(batch[1:]) if batch.startswith("p") else 7
    row = dict(batch=batch, seed=seed, level=level, method=method,
               zone_m=zone if method == "R1" else None, threshold_s=threshold if method == "R1" else None,
               count=task["count"], mix=task["mix"], tau=task["tau"],
               cav_count=counts["cav"], hdv_count=counts["hv_normal"], arrived=len(r["arrivals"]),
               complete=int(r["complete"]), timeout=int(r["timeout"]),
               collisions=len(r["collision_records"]), collision_xml=r["collision_xml_records"],
               teleports=len(r["teleports"]), crossing_alerts=r["ssm"]["crossing"]["alerts"],
               hdv_events=len(events), hdv_event_vehicles=len({e["vehicle"] for e in events}),
               hdv_event_s=sum(e["duration_s"] for e in events),
               jerk_exceed_steps=sum(v["exceed_samples"] for v in cavs),
               jerk_valid_steps=sum(v["valid_jerk_samples"] for v in cavs),
               jerk_exceed_vehicles=sum(v["exceed_samples"] > 0 for v in cavs),
               jerk_valid_vehicles=sum(v["valid_jerk_samples"] > 0 for v in cavs),
               max_command_jerk=r["max_command_jerk"],
               active_vehicle_s=active * DT, changed_vehicle_s=changed * DT,
               changed_vehicles=len(altered_vehicles), censored_vehicle_s=r["censored_vehicle_seconds"],
               tv=r["team_s"] / task["count"] if r["complete"] else None,
               team_s=r["team_s"], cav_s=r["cav_s"], hdv_s=r["hdv_s"])
    valid = r["complete"] and not r["teleports"]
    for kind, label in (("cav", "cav"), ("hv_normal", "hdv")):
        near = DT * queue[kind, "entrance_queue_s"]
        far = DT * queue[kind, "upstream_queue_s"]
        row[f"{label}_queue_s_per_vehicle"] = (near + far) / counts[kind] if valid else None
    for region in ("entrance_queue_s", "upstream_queue_s"):
        row[region] = DT * sum(queue[k, region] for k in counts) if valid else None
    return row


def dump_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def collect(output, archive, batch, workers):
    root = archive if batch == "p7" else output / batch
    jobs = [(root, batch, seed, method) for seed in SEEDS
            for method in (METHODS if batch.startswith("p") else ("R1",))]
    with ProcessPoolExecutor(workers) as pool:
        rows = list(pool.map(task_row, jobs))
    if batch == "p7":
        old = {(r["seed"], r["method"]): r for r in read_json(archive / "outcomes.json")}
        for row in rows:
            ref = old[row["seed"], row["method"]]
            assert abs(row["tv"] - ref["team_per_vehicle"]) < 1e-8
            assert abs(row["entrance_queue_s"] + row["upstream_queue_s"] - ref["approach_queue_s"]) < 1e-6
            assert row["hdv_events"] == ref["hdv_emergency_events"]
            assert row["jerk_exceed_steps"] == ref["cav_jerk_exceed_steps"]
            assert abs(row["changed_vehicle_s"] - DT * ref["command"].get("changed_steps", 0)) < 1e-8
    (output / f"{batch}_metrics.json").write_text(json.dumps(rows, allow_nan=False), encoding="utf-8")
    print(f"{batch}: {len(rows)} task rows", flush=True)


def bootstrap_indices(rows):
    rng = random.Random(2701)
    strata = sorted({(r["count"], r["mix"], r["tau"]) for r in rows})
    groups = []
    for cell in strata:
        ids = [i for i, r in enumerate(rows) if (r["count"], r["mix"], r["tau"]) == cell]
        assert len(ids) == 5
        groups.append(ids)
    return np.array([[i for group in groups for i in rng.choices(group, k=len(group))]
                     for _ in range(10000)])


def contrast(values, draws):
    if not np.isfinite(values).all():
        return dict(mean=None, lo=None, hi=None, wins=None)
    sampled = values[draws].mean(axis=1)
    lo, hi = np.sort(sampled)[[249, 9749]]
    return dict(mean=float(values.mean()), lo=float(lo), hi=float(hi), wins=int((values < -1e-8).sum()))


def average(rows, key):
    values = [r[key] for r in rows]
    return float(np.mean(values)) if all(v is not None for v in values) else None


def compare_zone_motion(output, archive, batch, seed):
    folders = [root / "runs" / str(seed) / "R1" for root in (archive, output / batch)]
    results = [read_json(f / "result.json") for f in folders]
    paths = [f / "trajectory.jsonl.gz" for f in folders]
    same_motion = True
    max_delta = 0.0
    with gzip.open(paths[0], "rt") as center, gzip.open(paths[1], "rt") as variant:
        for left, right in zip_longest(center, variant):
            if left is None or right is None:
                same_motion = False
                break
            a, b = json.loads(left), json.loads(right)
            same_motion &= a["time"] == b["time"] and a["vehicles"] == b["vehicles"]
            for v in a["commands"].keys() & b["commands"].keys():
                max_delta = max(max_delta, abs(a["commands"][v] - b["commands"][v]))
    return dict(seed=seed, zone_m=GATES[batch][0], same_logged_motion=int(same_motion),
                same_arrivals=int(results[0]["arrivals"] == results[1]["arrivals"]),
                max_aligned_command_difference_mps2=max_delta)


def summarize(output, tables):
    batches = [f"p{n}" for n in LEVELS] + list(GATES)
    rows = [r for batch in batches for r in read_json(output / f"{batch}_metrics.json")]
    by_key = {(r["batch"], r["seed"], r["method"]): r for r in rows}
    assert len(by_key) == len(rows) == 640
    tables.mkdir(exist_ok=True, parents=True)
    dump_csv(tables / "task_metrics.csv", rows)
    regimes = [(22, "straight"), (22, "turning"), (44, "straight"), (44, "turning")]
    gradients, shifts, burdens, gate_rows, rates = [], [], [], [], []
    for regime in [None, *regimes]:
        base = [by_key["p7", s, "R1"] for s in SEEDS]
        if regime is not None:
            base = [r for r in base if (r["count"], r["mix"]) == regime]
        seeds = [r["seed"] for r in base]
        draws = bootstrap_indices(base)
        group = dict(count=regime[0] if regime else "all", mix=regime[1] if regime else "all",
                     paired_tasks=len(base))

        def series(batch, method, key):
            return np.array([by_key[batch, s, method][key] for s in seeds], dtype=float)

        for level in LEVELS:
            batch = f"p{level}"
            for method in METHODS:
                subset = [by_key[batch, s, method] for s in seeds]
                burdens.append(dict(**group, level=level, method=method, **{k: average(subset, k)
                    for k in ("cav_queue_s_per_vehicle", "hdv_queue_s_per_vehicle",
                              "active_vehicle_s", "changed_vehicle_s", "changed_vehicles")}))
            for comparator in ("R1-C", "NCS"):
                delta = series(batch, "R1", "tv") - series(batch, comparator, "tv")
                gradients.append(dict(**group, level=level, comparator=comparator, **contrast(delta, draws)))
                if level != 7:
                    center = series("p7", "R1", "tv") - series("p7", comparator, "tv")
                    shifts.append(dict(**group, level=level, reference_level=7, comparator=comparator,
                                       **contrast(delta - center, draws)))
        for batch in ("p7", *GATES):
            subset = [by_key[batch, s, "R1"] for s in seeds]
            row = dict(**group, zone_m=subset[0]["zone_m"], threshold_s=subset[0]["threshold_s"])
            for comp, name, method in (("p7", "vs_cruise", "R1-C"), ("p7", "vs_center", "R1")):
                stats = contrast(series(batch, "R1", "tv") - series(comp, method, "tv"), draws)
                row.update({f"{name}_{k}": v for k, v in stats.items()})
            for field in ("entrance_queue_s", "upstream_queue_s", "cav_queue_s_per_vehicle", "hdv_queue_s_per_vehicle"):
                diff = series(batch, "R1", field) - series("p7", "R1-C", field)
                row[f"{field}_vs_cruise"] = float(diff.mean()) if np.isfinite(diff).all() else None
            row.update(active_vehicle_s=average(subset, "active_vehicle_s"),
                       changed_vehicle_s=average(subset, "changed_vehicle_s"),
                       hdv_events=sum(r["hdv_events"] for r in subset),
                       tasks_with_emergency=sum(r["hdv_events"] > 0 for r in subset))
            gate_rows.append(row)
    for batch, method in sorted({(r["batch"], r["method"]) for r in rows}):
        subset = [r for r in rows if r["batch"] == batch and r["method"] == method]
        fields = ("complete", "timeout", "arrived", "collisions", "collision_xml", "teleports",
                  "crossing_alerts", "hdv_events", "hdv_event_vehicles", "hdv_event_s",
                  "jerk_exceed_steps", "jerk_valid_steps", "jerk_exceed_vehicles", "jerk_valid_vehicles")
        rates.append(dict(batch=batch, method=method, runs=len(subset),
                          planned=sum(r["count"] for r in subset),
                          **{field: sum(r[field] for r in subset) for field in fields}))
    for name, data in (("fig4_travel_time", gradients), ("penetration_vs_baseline", shifts),
                       ("table3_queue", burdens), ("table4_gate", gate_rows), ("batch_outcomes", rates)):
        dump_csv(tables / f"{name}.csv", data)
    plot_gradients(gradients, regimes, tables)
    archive = Path(read_json(output / "protocol.json")["archive"])
    motion = [compare_zone_motion(output, archive, batch, s)
              for batch in ("zone10", "zone25") for s in SEEDS]
    dump_csv(tables / "gate_zone_motion_pairs.csv", motion)


def plot_gradients(gradients, regimes, tables):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.1), sharex=True, sharey=True, layout="constrained")
    for ax, (n, mix) in zip(axes.flat, regimes):
        ax.axhline(0, linewidth=0.8, color="0.55", linestyle="--")
        for comp, dx, style, color in (("R1-C", -0.1, "o", "#215784"), ("NCS", 0.1, "s", "#a44b18")):
            data = [r for r in gradients if (r["count"], r["mix"], r["comparator"]) == (n, mix, comp)]
            y = np.array([r["mean"] for r in data], dtype=float)
            ci = np.array([[r["lo"], r["hi"]] for r in data], dtype=float)
            ax.errorbar(np.array(LEVELS) + dx, y, yerr=[y-ci[:, 0], ci[:, 1]-y],
                        fmt=style+"-", color=color, capsize=3, markersize=4, linewidth=1.3,
                        label="R1 minus " + comp)
        ax.set_title(f"{n} vehicles, " + ("straight-heavy" if mix == "straight" else "turning-heavy"), fontsize=11)
        ax.set_xticks(LEVELS, [f"{k}/11" for k in LEVELS])
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.supxlabel("CAV penetration")
    fig.supylabel("Paired travel-time difference (s/vehicle)")
    fig.savefig(tables / "fig4_penetration.pdf")
    fig.savefig(tables / "fig4_penetration.png", dpi=240)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("collect", "summarize"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tables", type=Path)
    parser.add_argument("--batch", nargs="+")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.phase == "collect":
        archive = Path(read_json(args.output / "protocol.json")["archive"])
        for batch in args.batch:
            collect(args.output, archive, batch, args.workers)
    else:
        summarize(args.output, args.tables)


if __name__ == "__main__":
    main()
