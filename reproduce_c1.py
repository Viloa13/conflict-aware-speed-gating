"""Reconstruct the spatial moderation cohort and verify the reported estimates."""

import argparse
import csv
import gzip
from pathlib import Path
import subprocess

from admission.c1_analysis import describe, read_json, summarize, task_row
from admission.intersection_admission_study import RoadModel, generate_task, write_routes
from admission.non_conflict_speed import moderation_commands
from admission.replay import run_episode, sumo_tools, write_json


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data/c1"


def reconstruct(output, road, plans):
    (output / "tasks").mkdir(parents=True, exist_ok=True)
    for plan in plans:
        seed = plan["seed"]
        regenerated = generate_task(road, seed, plan["count"], plan["mix"], plan["tau"])
        assert regenerated == plan, seed
        write_json(output / "tasks" / f"{seed}.json", regenerated)
        write_routes(regenerated, output / "tasks" / f"{seed}.rou.xml", ROOT / "assets/vehicle_types.rou.xml")


def verify(output):
    actual = summarize(read_json(DATA / "outcomes.json"))
    assert actual == read_json(DATA / "comparison.json")
    write_json(output / "c1_comparison.json", actual)
    with gzip.open(DATA / "archived_closed_steps.csv.gz", "rt", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    cmd = [float(r["command"]) for r in rows]
    delta = [float(r["delta"]) for r in rows]
    motion = [float(r["actual"]) for r in rows]
    audit = read_json(DATA / "command_audit.json")
    assert len(rows) == audit["active_steps"]
    assert sum(c < -1e-7 for c in cmd) == audit["negative_commands"]
    assert sum(d < -1e-7 for d in delta) == audit["changed_steps"]
    assert sum(a < -0.1 for a in motion) == audit["actual_decel"]
    assert sum(float(r["floored_accel_error"]) < -1e-5 for r in rows) == audit["slower_than_prediction"]
    assert describe(delta) == audit["delta"]
    assert describe([d for d in delta if d < -1e-7]) == audit["delta_when_changed"]
    first = {}
    for r in rows:
        first.setdefault((r["seed"], r["vehicle"]), float(r["command"]))
    assert len(first) == audit["activated_vehicles"]
    assert sum(c >= -1e-7 for c in first.values()) == audit["first_nonnegative"]
    print("Verified 40 task plans, 120 task outcomes and 183,892 closed vehicle steps.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "reproduced/c1")
    parser.add_argument("--seed", type=int, choices=range(93000, 93040))
    parser.add_argument("--method", choices=("R1-C", "R1", "NCS"), default="NCS")
    args = parser.parse_args()
    road = RoadModel.read(ROOT / "assets/l2a.net.xml")
    plans = read_json(DATA / "protocol.json")["task_specs"]
    reconstruct(args.output, road, plans)
    if args.seed is None:
        verify(args.output)
        return
    version = subprocess.check_output([str(sumo_tools()[0]), "--version"], text=True).splitlines()[0]
    assert version.split()[-1] == "1.27.1", version
    task = next(p for p in plans if p["seed"] == args.seed)
    kwargs = {"command_function": moderation_commands} if args.method == "NCS" else {}
    run_episode(args.output, task, args.method, **kwargs)
    row = task_row(task, args.method, args.output, road)
    archived = next(r for r in read_json(DATA / "outcomes.json")
                    if r["seed"] == args.seed and r["method"] == args.method)
    assert row == archived
    print(f"Verified replay endpoints for {args.seed}/{args.method}.")


if __name__ == "__main__":
    main()
