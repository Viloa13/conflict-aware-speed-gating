"""Freeze and execute the three-controller, 40-task C1 comparison."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import gzip
import json
from pathlib import Path
import shutil
import subprocess

from scripts.run_route_a_validation import ASSETS, ROOT, run_episode, write_json
from src.src_ctde.intersection_admission_study import RoadModel, generate_task, write_routes
from src.src_ctde.non_conflict_speed import moderation_commands


METHODS = ("R1-C", "R1", "NCS")
SOURCE = (
    "scripts/run_route_a_c1.py", "scripts/run_route_a_validation.py",
    "src/src_ctde/non_conflict_speed.py", "src/src_ctde/intersection_admission_study.py",
    "src/src_ctde/environment_contract.py", "src/src_ctde/action_mapping.py",
    "assets/scenarios/l3/l2a.net.xml", "assets/scenarios/l3/l3_with_hvs.rou.xml",
)


def freeze(output):
    version = subprocess.check_output(["sumo", "--version"], text=True).splitlines()[0]
    assert version.split()[-1] == "1.27.1"
    (output / "tasks").mkdir(parents=True)
    road = RoadModel.read(ASSETS / "l2a.net.xml")
    tasks = []
    for count in (22, 44):
        for mix in ("straight", "turning"):
            for tau in (1.0, 1.3):
                for _ in range(5):
                    task = generate_task(road, 93000 + len(tasks), count, mix, tau)
                    tasks.append(task)
                    prefix = str(task["seed"])
                    write_json(output / "tasks" / f"{prefix}.json", task)
                    write_routes(task, output / "tasks" / f"{prefix}.rou.xml",
                                 ASSETS / "l3_with_hvs.rou.xml")
    for relative in SOURCE:
        target = output / "source" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / relative, target)
    write_json(output / "protocol.json", dict(
        frozen_utc=datetime.now(timezone.utc).isoformat(), sumo=version, methods=METHODS,
        task_specs=tasks, main_replays=120, correctness_cases=[93000, 93030],
        ncs=dict(approach_m=15, buffer_m=2, reference_decel_mps2=2.5, target_floor_mps=5.5,
                 floor_basis="Network limitTurnSpeed, preserving a positive through target.",
                 target="min(lane speed limit, max(5.5, sqrt(5*max(0,d-2))))",
                 release="On leaving the last 15 m of the incoming lane."),
        common=dict(dt_s=0.1, feedback_gain_per_s=1, acceleration_bounds_mps2=[-5, 3],
                    command_jerk_mps3=10, speed_mode=31, lane_change_mode=0),
        primary="R1 minus NCS scheduled-departure team time divided by roster size.",
        secondary="Both versus R1-C, class time, approach queues, completion, safety and command exposure.",
        bootstrap=dict(draws=10000, seed=2701, unit="paired traffic task within configuration",
                       aggregation="equal configuration weights", interval="95% percentile"),
        interpretation="An interval excluding zero supports a mean difference for the tested systems. "
                       "Report completion and intervention dose separately. A difference does not isolate information "
                       "when dose or timing differs. No efficiency estimates from a selected complete-only subset.",
    ))
    print("Frozen 40 tasks and NCS", flush=True)


def episode(output, task, method):
    if method == "NCS":
        return run_episode(output, task, method, command_function=moderation_commands)
    return run_episode(output, task, method)


def check_ncs(output, task):
    seed = task["seed"]
    directory = output / "runs" / str(seed) / "NCS"
    result = (json.loads((directory / "result.json").read_text(encoding="utf-8"))
              if (directory / "result.json").exists() else episode(output, task, "NCS"))
    samples = 0
    with gzip.open(directory / "trajectory.jsonl.gz", "rt", encoding="utf-8") as trace:
        for line in trace:
            frame = json.loads(line)
            for vehicle in frame["gate_closed"]:
                assert frame["targets"][vehicle] > 0
                samples += 1
    assert samples > 0
    return dict(seed=seed, positive_target_steps=samples, registered=result["configured_count"],
                arrived=len(result["arrivals"]), command_jerk=result["max_command_jerk"],
                collisions=len(result["collision_records"]), teleports=len(result["teleports"]))


def run(output, workers):
    protocol = json.loads((output / "protocol.json").read_text(encoding="utf-8"))
    for relative in SOURCE:
        assert (ROOT / relative).read_bytes() == (output / "source" / relative).read_bytes(), relative
    tasks = protocol["task_specs"]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        checks = [pool.submit(check_ncs, output, t) for t in tasks if t["seed"] in protocol["correctness_cases"]]
        checks = [f.result() for f in checks]
        write_json(output / "execution_checks.json", checks)
        print("NCS execution", checks, flush=True)
        assert all(c["registered"] == c["arrived"] and c["arrived"] in (22, 44)
                   and c["collisions"] == c["teleports"] == 0 for c in checks)
        futures = {}
        completed = 0
        for task in tasks:
            for method in METHODS:
                result = output / "runs" / str(task["seed"]) / method / "result.json"
                if result.exists():
                    completed += 1
                else:
                    futures[pool.submit(episode, output, task, method)] = (task["seed"], method)
        for future in as_completed(futures):
            result = future.result()
            completed += 1
            print(completed, "/120", *futures[future], "complete", result["complete"], flush=True)
    assert completed == 120


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "run"))
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.phase == "freeze":
        freeze(args.output_dir.resolve())
    else:
        run(args.output_dir.resolve(), args.workers)


if __name__ == "__main__":
    main()
