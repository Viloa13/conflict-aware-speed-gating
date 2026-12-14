"""Paired Route A penetration and one-factor gate experiments."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from itertools import product
import json
from pathlib import Path
import random
import shutil
import subprocess

import networkx as nx

from scripts.run_route_a_c1 import METHODS, SOURCE
from scripts.run_route_a_validation import ASSETS, ROOT, run_episode, write_json
from src.src_ctde.intersection_admission_study import control_commands, write_routes
from src.src_ctde.non_conflict_speed import moderation_commands


LEVELS = (2, 4, 7, 9)
GATES = {"zone10": (10, 1.5), "zone25": (25, 1.5),
         "time10": (15, 1.0), "time25": (15, 2.5)}
SEEDS = range(93000, 93040)


def balanced_selection(task, fixed, available, target):
    """First minimize approach imbalance, then squared turn-mix error, then seeded ranks."""
    fleet = task["vehicles"]
    size = len(fleet)
    by_id = {v["id"]: v for v in fleet}
    origins = sorted({v["origin"] for v in fleet})
    fixed_origins = Counter(by_id[v]["origin"] for v in fixed)
    capacity = Counter(by_id[v]["origin"] for v in available)
    extra = target - len(fixed)
    options = [q for q in product(*(range(capacity[o] + 1) for o in origins)) if sum(q) == extra]

    def imbalance(quota):
        return sum((fixed_origins[o] + n) ** 2 for o, n in zip(origins, quota))

    best_balance = min(map(imbalance, options))
    ordered = sorted(available)
    random.Random(task["seed"] * 100 + target).shuffle(ordered)
    fixed_turns = Counter(by_id[v]["direction"] for v in fixed)
    fleet_turns = Counter(v["direction"] for v in fleet)
    # A unit improvement in turn composition outweighs all possible rank differences.
    scale = size * size + 1
    graph = nx.DiGraph()
    graph.add_node("sink", demand=extra)
    for rank, vid in enumerate(ordered):
        origin, turn = by_id[vid]["origin"], by_id[vid]["direction"]
        graph.add_edge(origin, vid, capacity=1, weight=rank)
        graph.add_edge(vid, turn, capacity=1, weight=0)
    for turn, count in fleet_turns.items():
        for j in range(1, extra + 1):
            # Increment of squared deviation from target * count / size, scaled by size.
            k = fixed_turns[turn] + j
            marginal = (2 * k - 1) * size - 2 * target * count
            slot = (turn, j)
            graph.add_edge(turn, slot, capacity=1, weight=marginal * scale)
            graph.add_edge(slot, "sink", capacity=1, weight=0)
    best_cost = None
    for quota in options:
        if imbalance(quota) != best_balance:
            continue
        for origin, n in zip(origins, quota):
            graph.add_node(origin, demand=-n)
        cost, flow = nx.network_simplex(graph)
        if best_cost is None or cost < best_cost:
            best_cost = cost
            chosen = fixed | {v for v in ordered if flow[by_id[v]["origin"]][v]}
    return chosen


def nested_tasks(task):
    fleet = task["vehicles"]
    original = {v["id"] for v in fleet if v["type"] == "cav"}
    all_ids = {v["id"] for v in fleet}
    size = task["count"]
    low = balanced_selection(task, set(), original, 2 * size // 11)
    middle = balanced_selection(task, low, original - low, 4 * size // 11)
    high = balanced_selection(task, original, all_ids - original, 9 * size // 11)
    assert low < middle < original < high
    assert set(Counter(v["origin"] for v in fleet if v["id"] in low).values()) == {size // 22}
    tasks = {}
    for level, cavs in zip(LEVELS, (low, middle, original, high)):
        assert len(cavs) == level * size // 11
        vehicles = [dict(v, type="cav" if v["id"] in cavs else "hv_normal") for v in fleet]
        tasks[level] = dict(task, vehicles=vehicles)
    assert tasks[7] == task
    return tasks


def prepare(archive, output):
    version = subprocess.check_output(["sumo", "--version"], text=True).splitlines()[0]
    assert version.split()[-1] == "1.27.1"
    output.mkdir(parents=True, exist_ok=False)
    batches = [f"p{level}" for level in (2, 4, 9)] + list(GATES)
    for batch in batches:
        (output / batch / "tasks").mkdir(parents=True)
    jobs = []
    for seed in SEEDS:
        task = json.loads((archive / "tasks" / f"{seed}.json").read_text(encoding="utf-8"))
        levels = nested_tasks(task)
        for batch in batches:
            level = int(batch[1:]) if batch.startswith("p") else 7
            modified = levels[level]
            directory = output / batch / "tasks"
            write_json(directory / f"{seed}.json", modified)
            write_routes(modified, directory / f"{seed}.rou.xml", ASSETS / "l3_with_hvs.rou.xml")
            for method in METHODS if level != 7 else ("R1",):
                jobs.append((batch, seed, method))
    assert len(jobs) == len(set(jobs)) == 520
    for relative in (*SOURCE, "scripts/run_route_a_sensitivity.py"):
        dest = output / "source" / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / relative, dest)
    write_json(output / "protocol.json", dict(
        sumo=version, archive=str(archive), levels=LEVELS, gates=GATES, jobs=jobs,
        baseline="p7 and R1 (15 m, 1.5 s) reuse the 120 archived C1 runs",
        sampling="Nested fixed-roster classes, minimum squared origin counts, then minimum squared "
                 "deviation from fleet turn shares, then seed-specific random ranks.",
        bootstrap="Paired seeds jointly across levels and methods within count, mix and tau. "
                  "10000 draws; equal cell weights; seed 2701; percentile 95% interval.",
        queue="Speed <= 0.5 m/s on an incoming lane, split at a fixed 15 m.",
        dose="Whole-approach CAV vehicle-seconds with command below same-state cruise by >1e-7 m/s2.",
    ))


def episode(output, job):
    batch, seed, method = job
    folder = output / batch
    task = json.loads((folder / "tasks" / f"{seed}.json").read_text(encoding="utf-8"))
    if method == "NCS":
        command = moderation_commands
    else:
        zone, threshold = GATES.get(batch, (15, 1.5))
        command = partial(control_commands, zone_m=zone, lookahead_s=threshold)
    return run_episode(folder, task, method, command_function=command)["complete"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "run"))
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    output = args.output.resolve()
    if args.phase == "prepare":
        prepare(args.archive.resolve(), output)
        return
    jobs = json.loads((output / "protocol.json").read_text(encoding="utf-8"))["jobs"]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(episode, output, job) for job in jobs
                   if not (output / job[0] / "runs" / str(job[1]) / job[2] / "result.json").exists()]
        for n, future in enumerate(as_completed(futures), len(jobs) - len(futures) + 1):
            complete = future.result()
            if n % 20 == 0 or not complete:
                print(f"{n}/{len(jobs)} runs recorded; last run complete={complete}", flush=True)


if __name__ == "__main__":
    main()
