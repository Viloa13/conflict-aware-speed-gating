"""Analyze paired C1 outcomes and the archival same-state command audit."""

import argparse
from collections import Counter
import csv
import gzip
import json
from pathlib import Path
from statistics import mean, median

from scripts.analyze_route_a_confirmation import paired_estimate
from scripts.run_route_a_c1 import METHODS
from scripts.run_route_a_validation import ASSETS, write_json
from src.src_ctde.admission_execution_audit import execution_audit, quantile
from src.src_ctde.admission_mechanisms import audit_frames, emergency_events
from src.src_ctde.intersection_admission_study import DT, RoadModel


FIELDS = ("team_per_vehicle", "cav_s", "hdv_s", "entrance_s", "approach_queue_s")
EPS = 1e-7


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def frames_at(directory):
    with gzip.open(directory / "trajectory.jsonl.gz", "rt", encoding="utf-8") as trace:
        return [json.loads(line) for line in trace]


def command_steps(frames, road):
    before, previous = {}, {}
    for frame in frames:
        after = frame["vehicles"]
        closed = set(frame["gate_closed"])
        for vehicle, command in frame["commands"].items():
            if vehicle not in before or vehicle not in after:
                continue
            lane, position, speed = before[vehicle][:3]
            raw = max(-5.0, min(3.0, road.limits[lane] - speed))
            prior = previous.get(vehicle, 0.0)
            cruise = max(prior - 1.0, min(prior + 1.0, raw))
            target = frame["targets"][vehicle]
            actual = (after[vehicle][2] - speed) / DT
            assert abs(actual - after[vehicle][3]) < 1e-6
            approach = lane in road.incoming and road.lengths[lane] - position <= 15.0
            delta = command - cruise
            assert delta <= EPS and (vehicle in closed or abs(delta) <= EPS)
            effective = (max(0.0, speed + command * DT) - speed) / DT
            yield (vehicle, approach, vehicle in closed, target < road.limits[lane] - EPS,
                   command, delta, actual, actual - effective)
        before = after
        previous.update(frame["commands"])


def command_summary(steps):
    totals = Counter()
    closed_delta, command_error = [], []
    changed_vehicles, activated = set(), set()
    for vehicle, approach, active, lower_target, command, delta, actual, error in steps:
        if approach:
            totals["approach_steps"] += 1
        if not active:
            continue
        if vehicle not in activated:
            totals["first_nonnegative"] += command >= -EPS
            activated.add(vehicle)
        totals["active_steps"] += 1
        totals["target_lowered"] += lower_target
        totals["negative_commands"] += command < -EPS
        totals["actual_decel"] += actual < -0.1
        totals["actual_negative"] += actual < -EPS
        totals["slower_than_prediction"] += error < -1e-5
        closed_delta.append(delta)
        command_error.append(abs(actual - command))
        if delta < -EPS:
            totals["changed_steps"] += 1
            changed_vehicles.add(vehicle)
    return dict(totals, activated_vehicles=len(activated), changed_vehicles=len(changed_vehicles)), closed_delta, command_error


def command_archive(discovery, confirmation, output, road):
    task_rows, deltas, errors = [], [], []
    with gzip.open(output / "archived_closed_steps.csv.gz", "wt", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("seed", "vehicle", "command", "delta", "actual", "floored_accel_error"))
        for root in (discovery, confirmation):
            for directory in sorted((root / "runs").glob("*/R1")):
                seed = int(directory.parent.name)
                steps = list(command_steps(frames_at(directory), road))
                row, ds, es = command_summary(steps)
                task_rows.append(dict(seed=seed, **row))
                deltas.extend(ds)
                errors.extend(es)
                writer.writerows((seed, vehicle, command, delta, actual, error)
                                 for vehicle, _, active, _, command, delta, actual, error in steps if active)
    assert {r["seed"] for r in task_rows} == set(range(91000, 91040)) | set(range(92000, 92040))
    out = dict(archive_tasks=task_rows)
    out.update({key: sum(r.get(key, 0) for r in task_rows)
                for key in ("active_steps", "negative_commands", "actual_decel", "actual_negative",
                            "slower_than_prediction", "changed_steps", "activated_vehicles", "first_nonnegative")})
    assert (out["active_steps"], out["changed_steps"], out["slower_than_prediction"]) == (183892, 96018, 98451)
    out["delta"] = describe(deltas)
    out["delta_when_changed"] = describe([d for d in deltas if d < -EPS])
    out["absolute_command_acceleration_error"] = describe(errors)
    write_json(output / "command_audit.json", out)


def describe(values):
    return dict(mean=mean(values), minimum=min(values), maximum=max(values),
                **{f"p{p}": quantile(values, p / 100) for p in (5, 25, 50, 75, 95)}) if values else None


def task_row(task, method, root, road):
    directory = root / "runs" / str(task["seed"]) / method
    result = read_json(directory / "result.json")
    frames = frames_at(directory)
    parameters = result["vehicle_parameters"]
    vehicles = execution_audit(frames, parameters, task["seed"], method)["vehicles"]
    cavs = [v for v in vehicles if v["type"] == "cav"]
    events = emergency_events(frames, parameters)
    dose, deltas, _ = command_summary(command_steps(frames, road))
    row = {k: result[k] for k in ("seed", "count", "mix", "tau", "complete", "cav_s", "hdv_s", "team_s")}
    row.update(method=method, arrived=len(result["arrivals"]), cav_count=task["count"] * 7 // 11,
               hdv_count=task["count"] * 4 // 11, collision_records=len(result["collision_records"]),
               teleports=len(result["teleports"]), hdv_emergency_events=len(events),
               hdv_emergency_vehicles=len({e["vehicle"] for e in events}),
               hdv_emergency_duration_s=sum(e["duration_s"] for e in events),
               hdv_peak_braking=min(result["hdv_min_accel"].values()),
               cav_jerk_vehicles=sum(v["exceed_samples"] > 0 for v in cavs),
               cav_jerk_valid_vehicles=sum(v["valid_jerk_samples"] > 0 for v in cavs),
               cav_jerk_exceed_steps=sum(v["exceed_samples"] for v in cavs),
               cav_jerk_valid_steps=sum(v["valid_jerk_samples"] for v in cavs),
               cav_jerk_peak=max((v["peak_abs_jerk"] for v in cavs if v["peak_abs_jerk"] is not None), default=None),
               entrance_s=None, approach_queue_s=None, team_per_vehicle=None,
               command=dict(dose, mean_changed_delta=mean([d for d in deltas if d < -EPS]) if dose.get("changed_steps") else None))
    if result["complete"]:
        partition, _, _ = audit_frames(task, result, frames, road)
        row["team_per_vehicle"] = result["team_s"] / result["count"]
        row["entrance_s"] = sum(v["entrance_queue_s"] for v in partition)
        row["approach_queue_s"] = row["entrance_s"] + sum(v["upstream_queue_s"] for v in partition)
    return row


def summarize(rows):
    by_seed = {s: {r["method"]: r for r in rows if r["seed"] == s} for s in range(93000, 93040)}
    assert len(rows) == 120 and all(set(task) == set(METHODS) for task in by_seed.values())
    out = dict(methods={}, comparisons={})
    for method in METHODS:
        cohort = [task[method] for task in by_seed.values()]
        complete = sum(r["complete"] for r in cohort)
        out["methods"][method] = dict(complete=complete, total=len(cohort),
            **{key: sum(r[key] for r in cohort) for key in (
                "arrived", "cav_count", "hdv_count", "collision_records", "teleports", "hdv_emergency_events",
                "hdv_emergency_vehicles", "hdv_emergency_duration_s", "cav_jerk_vehicles", "cav_jerk_valid_vehicles",
                "cav_jerk_exceed_steps", "cav_jerk_valid_steps")},
            hdv_emergency_tasks=sum(r["hdv_emergency_events"] > 0 for r in cohort),
            hdv_peak_braking=min(r["hdv_peak_braking"] for r in cohort),
            cav_jerk_peak=max(r["cav_jerk_peak"] for r in cohort),
            **{f"mean_{key}": mean(r[key] for r in cohort) if complete == len(cohort) else None
               for key in (*FIELDS, "team_s")})
        command = {key: sum(r["command"].get(key, 0) for r in cohort) for key in (
            "approach_steps", "active_steps", "changed_steps", "activated_vehicles", "changed_vehicles",
            "negative_commands", "actual_decel", "target_lowered")}
        command["changed_vehicle_seconds"] = command["changed_steps"] * DT
        command["active_vehicle_seconds"] = command["active_steps"] * DT
        command["mean_changed_delta"] = (sum(r["command"]["mean_changed_delta"] * r["command"]["changed_steps"]
                                             for r in cohort if r["command"].get("changed_steps"))
                                         / command["changed_steps"] if command["changed_steps"] else None)
        out["methods"][method]["command"] = command
    for a, b in (("R1", "NCS"), ("R1", "R1-C"), ("NCS", "R1-C")):
        pairs = []
        for seed, task in by_seed.items():
            one, two = task[a], task[b]
            p = dict(seed=seed, **{k: one[k] for k in ("count", "mix", "tau")})
            for field in FIELDS:
                p[field] = one[field] - two[field] if one[field] is not None and two[field] is not None else None
            pairs.append(p)
        cells = sorted({(p["count"], p["mix"], p["tau"]) for p in pairs})
        groups = dict(all=pairs, high_straight=[p for p in pairs if p["count"] == 44 and p["mix"] == "straight"])
        for n, mix, tau in cells:
            groups[f"{n}_{mix}_{tau}"] = [p for p in pairs if (p["count"], p["mix"], p["tau"]) == (n, mix, tau)]
        out["comparisons"][f"{a} minus {b}"] = dict(pairs=pairs, groups={
            name: {field: dict(paired_estimate(group, field),
                               median=median(p[field] for p in group) if all(p[field] is not None for p in group) else None)
                   for field in FIELDS} for name, group in groups.items()})
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("audit", "outcomes", "summarize"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--discovery", type=Path)
    parser.add_argument("--confirmation", type=Path)
    args = parser.parse_args()
    road = RoadModel.read(ASSETS / "l2a.net.xml")
    if args.phase == "audit":
        command_archive(args.discovery, args.confirmation, args.output, road)
    elif args.phase == "outcomes":
        protocol = read_json(args.output / "protocol.json")
        rows = [task_row(task, method, args.output, road)
                for task in protocol["task_specs"] for method in METHODS]
        write_json(args.output / "outcomes.json", rows)
        write_json(args.output / "comparison.json", summarize(rows))
    else:
        write_json(args.output / "comparison.json", summarize(read_json(args.output / "outcomes.json")))


if __name__ == "__main__":
    main()
