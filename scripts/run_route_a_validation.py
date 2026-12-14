"""Run the frozen route-A paired intersection evaluation."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import gzip
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

from src.src_ctde.intersection_admission_study import (
    DT, METHODS, Observation, QueuePriorityAdmission, RoadModel,
    control_commands, generate_tasks, ssm_metrics, travel_costs, write_routes,
)


ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets/scenarios/l3"


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2)+"\n", encoding="utf-8")


def sumo_tools():
    executable = Path(shutil.which("sumo")).resolve()
    sys.path.insert(0, str(executable.parent.parent / "tools"))
    import traci
    from traci import constants as tc
    return executable, traci, tc


def arguments(task, directory, route_file, instrument):
    args = ["--net-file", str(ASSETS / "l2a.net.xml"), "--route-files", str(route_file),
            "--step-length", str(DT), "--route-steps", "0", "--seed", str(task["seed"]),
            "--end", str(task["end_time"]), "--precision", "10",
            "--collision.mingap-factor", "0", "--collision.action", "warn",
            "--no-step-log", "true", "--duration-log.disable", "true",
            "--log", str(directory / "sumo.log"),
            "--tripinfo-output", str(directory / "tripinfo.xml"),
            "--tripinfo-output.write-unfinished", "true"]
    if instrument:
        args += ["--collision.check-junctions", "true", "--collision-output", str(directory / "collisions.xml"),
                 "--device.ssm.explicit", ",".join(v["id"] for v in task["vehicles"]),
                 "--device.ssm.file", str(directory / "ssm.xml.gz"),
                 "--device.ssm.measures", "TTC PET DRAC", "--device.ssm.thresholds", "80 80 0",
                 "--device.ssm.range", "100", "--device.ssm.extratime", "5",
                 "--device.ssm.trajectories", "true", "--device.ssm.write-lane-positions", "true",
                 "--device.ssm.write-na", "true"]
    return args


def run_episode(output, task, method, instrument=True, check_directory=None,
                command_function=control_commands):
    output = Path(output)
    directory = Path(check_directory) if check_directory else output / "runs" / str(task["seed"]) / method
    directory.mkdir(parents=True, exist_ok=False)
    road = RoadModel.read(ASSETS / "l2a.net.xml")
    executable, traci, tc = sumo_tools()
    plans = {v["id"]: v for v in task["vehicles"]}
    cavs = {v for v, plan in plans.items() if plan["type"] == "cav"}
    hdvs = set(plans)-cavs
    destinations = {v: p["exit"] for v, p in plans.items()}
    args = arguments(task, directory, output / "tasks" / f'{task["seed"]}.rou.xml', instrument)
    configured, parameters, inserted, arrivals = set(), {}, {}, {}
    events = {v: dict(entry=None, front_exit=None, clear=None, entrance_wait_s=0.0,
                      zone_low_speed_s=0.0, gate_s=0.0, gate_events=[]) for v in plans}
    previous = dict.fromkeys(cavs, 0.0)
    if method == "QPA-v2":
        from src.src_ctde.qpa_feasible_execution import FeasibleQueuePriorityAdmission, feasible_commands
        qpa=FeasibleQueuePriorityAdmission(road)
        command_function=feasible_commands
    else:
        qpa = QueuePriorityAdmission(road) if method == "QPA" else None
    hdv_min = dict.fromkeys(hdvs, 0.0)
    hdv_brake = dict.fromkeys(hdvs, 0.0)
    hdv_hard = dict.fromkeys(hdvs, 0.0)
    auth_wait = dict.fromkeys(cavs, 0.0)
    longitudinal = dict(min_gap_m=None, min_gap_minus_minGap_m=None,
                        physical_overlap_samples=0, minGap_deviation_vehicle_seconds=0.0)
    collisions, teleports, probes = [], [], []
    last_closed = set()
    started = time.perf_counter()
    max_command_jerk = 0.0
    subscription_vars = (tc.VAR_LANE_ID, tc.VAR_LANEPOSITION, tc.VAR_SPEED, tc.VAR_POSITION,
                         tc.VAR_ACCELERATION, tc.VAR_ANGLE)
    with (directory / "process.log").open("w", encoding="utf-8") as process_log:
        traci.start([str(executable), *args], label="route_a", stdout=process_log)
        connection = traci.getConnection("route_a")

        def observe():
            ids = set(connection.vehicle.getIDList())
            assert ids <= plans.keys()
            for vehicle in sorted(ids-configured):
                api = connection.vehicle
                api.setSpeedMode(vehicle, 31)
                api.setLaneChangeMode(vehicle, 0)
                api.subscribe(vehicle, subscription_vars)
                inserted[vehicle] = api.getDeparture(vehicle)
                parameters[vehicle] = dict(type=plans[vehicle]["type"], length=api.getLength(vehicle),
                    width=api.getWidth(vehicle), decel=api.getDecel(vehicle), emergencyDecel=api.getEmergencyDecel(vehicle),
                    minGap=api.getMinGap(vehicle), tau=api.getTau(vehicle), speedFactor=api.getSpeedFactor(vehicle),
                    speedMode=api.getSpeedMode(vehicle), laneChangeMode=api.getLaneChangeMode(vehicle),
                    ssm_equipped=api.getParameter(vehicle, "has.ssm.device") if instrument else None)
                actual = parameters[vehicle]
                assert actual["speedMode"] == 31 and actual["laneChangeMode"] == 0
                assert abs(actual["speedFactor"]-plans[vehicle]["speed_factor"]) < 1e-10
                if vehicle in hdvs:
                    assert abs(actual["tau"]-task["tau"]) < 1e-10
                if instrument:
                    assert actual["ssm_equipped"] == "true"
                configured.add(vehicle)
            observed = connection.vehicle.getAllSubscriptionResults()
            return {v: Observation(observed[v][tc.VAR_LANE_ID], observed[v][tc.VAR_LANEPOSITION],
                                  observed[v][tc.VAR_SPEED], tuple(observed[v][tc.VAR_POSITION]),
                                  observed[v][tc.VAR_ACCELERATION], observed[v][tc.VAR_ANGLE]) for v in sorted(ids)}

        view = observe()
        try:
            with gzip.open(directory / "trajectory.jsonl.gz", "wt", encoding="utf-8") as trace:
                now = connection.simulation.getTime()
                while now < task["end_time"]-1e-8 and len(arrivals) < len(plans):
                    commands, closed, targets = command_function(method, road, view, cavs, destinations, previous, qpa, now)
                    for vehicle in sorted(closed-last_closed):
                        events[vehicle]["gate_events"].append(dict(time=now, event="closed"))
                    for vehicle in sorted(last_closed-closed):
                        events[vehicle]["gate_events"].append(dict(time=now, event="open"))
                    last_closed = closed
                    for vehicle in closed:
                        events[vehicle]["gate_s"] += DT
                    if qpa:
                        for vehicle in qpa.grants:
                            state = view.get(vehicle)
                            if state and state.lane in road.incoming and state.speed <= 0.5:
                                auth_wait[vehicle] += DT
                    for vehicle, acceleration in commands.items():
                        max_command_jerk = max(max_command_jerk, abs(acceleration-previous[vehicle])/DT)
                        connection.vehicle.setAcceleration(vehicle, acceleration, DT)
                        previous[vehicle] = acceleration
                    control_time = now
                    connection.simulationStep()
                    now = round(connection.simulation.getTime(), 10)
                    view = observe()
                    for vehicle in connection.simulation.getArrivedIDList():
                        arrivals[vehicle] = now
                    for event in connection.simulation.getCollisions():
                        collisions.append(dict(time=now, **{key: getattr(event, key) for key in
                            ("collider", "victim", "colliderSpeed", "victimSpeed", "type", "lane", "pos")}))
                    for vehicle in connection.simulation.getStartingTeleportIDList():
                        teleports.append(dict(time=now, vehicle=vehicle))
                    lane_vehicles = {}
                    for vehicle, state in view.items():
                        event = events[vehicle]
                        lane_vehicles.setdefault(state.lane, []).append(vehicle)
                        if state.lane in road.zone:
                            if event["entry"] is None:
                                event["entry"] = now
                            if state.speed <= 0.5:
                                event["zone_low_speed_s"] += DT
                        elif event["entry"] is not None and state.lane not in road.incoming:
                            if event["front_exit"] is None:
                                event["front_exit"] = now
                            if state.position >= parameters[vehicle]["length"] and event["clear"] is None:
                                event["clear"] = now
                        if state.lane in road.incoming and road.lengths[state.lane]-state.position <= 15.0 and state.speed <= 0.5:
                            event["entrance_wait_s"] += DT
                        if vehicle in hdvs:
                            hdv_min[vehicle] = min(hdv_min[vehicle], state.acceleration)
                            hdv_brake[vehicle] += DT if state.acceleration < -0.1 else 0.0
                            hdv_hard[vehicle] += DT if state.acceleration < -parameters[vehicle]["decel"]-1e-8 else 0.0
                    for ids in lane_vehicles.values():
                        ordered = sorted(ids, key=lambda v: view[v].position)
                        for follower, leader in zip(ordered, ordered[1:]):
                            gap = view[leader].position-parameters[leader]["length"]-view[follower].position
                            deviation = gap-parameters[follower]["minGap"]
                            longitudinal["min_gap_m"] = gap if longitudinal["min_gap_m"] is None else min(gap, longitudinal["min_gap_m"])
                            longitudinal["min_gap_minus_minGap_m"] = deviation if longitudinal["min_gap_minus_minGap_m"] is None else min(deviation, longitudinal["min_gap_minus_minGap_m"])
                            longitudinal["physical_overlap_samples"] += int(gap < -1e-8)
                            longitudinal["minGap_deviation_vehicle_seconds"] += DT if deviation < -1e-8 else 0.0
                    if round(now/DT) % 400 == 0:
                        probe = {v: dict(tau=connection.vehicle.getTau(v), minGap=connection.vehicle.getMinGap(v),
                                         speedFactor=connection.vehicle.getSpeedFactor(v)) for v in sorted(hdvs & view.keys())}
                        assert all(abs(value["tau"]-task["tau"]) < 1e-10 and value["minGap"] == 2.5 for value in probe.values())
                        probes.append(dict(time=now, hdvs=probe))
                    frame = dict(time=now, control_time=control_time,
                                 vehicles={v: [s.lane, s.position, s.speed, s.acceleration, *s.xy, s.angle] for v, s in view.items()},
                                 commands=commands, gate_closed=sorted(closed), targets=targets,
                                 grants=dict(qpa.grants) if qpa else {})
                    trace.write(json.dumps(frame, separators=(",", ":"))+"\n")
        finally:
            connection.close()
    assert max_command_jerk <= 10.0+1e-8
    result = travel_costs(task, arrivals, inserted, now)
    result.update(seed=task["seed"], method=method, count=task["count"], mix=task["mix"], tau=task["tau"],
        end_time=now, timeout=not result["complete"], collision_records=collisions, teleports=teleports,
        configured_count=len(configured), vehicle_parameters=parameters, hdv_parameter_probes=probes,
        entry_exit=events, hdv_min_accel=hdv_min, hdv_brake_time_s=hdv_brake, hdv_hard_brake_time_s=hdv_hard,
        longitudinal=longitudinal, max_command_jerk=max_command_jerk,
        qpa_events=qpa.events if qpa else [], qpa_pending_grants=dict(qpa.grants) if qpa else {},
        qpa_authorized_approach_stationary_s=auth_wait if qpa else {},
        wall_seconds=time.perf_counter()-started, instrumented=instrument,
        traffic_file=str(output / "tasks" / f'{task["seed"]}.rou.xml'))
    if instrument:
        result["ssm"] = ssm_metrics(directory / "ssm.xml.gz")
        result["collision_xml_records"] = len(ET.parse(directory / "collisions.xml").getroot().findall("collision"))
    if method == "QPA-v2":
        result["qpa_arming_records"]=qpa.arming_records
        result["qpa_infeasible_arming"]=qpa.infeasible_arming
        result["controller_revision"]="post-A2 QPA-v2; anticipatory bounded acceleration holding"
    write_json(directory / "result.json", result)
    return result


def observation_comparison(first_dir, second_dir):
    from itertools import zip_longest
    largest = 0.0
    frames = 0
    with gzip.open(Path(first_dir)/"trajectory.jsonl.gz", "rt", encoding="utf-8") as one, gzip.open(Path(second_dir)/"trajectory.jsonl.gz", "rt", encoding="utf-8") as two:
        for a, b in zip_longest(one, two):
            assert a is not None and b is not None, "observation changed episode length"
            a, b = json.loads(a), json.loads(b)
            assert a["time"] == b["time"] and a["vehicles"].keys() == b["vehicles"].keys()
            assert a["commands"] == b["commands"] and a["gate_closed"] == b["gate_closed"]
            for vehicle, state in a["vehicles"].items():
                other = b["vehicles"][vehicle]
                assert state[0] == other[0]
                largest = max(largest, *(abs(x-y) for x, y in zip(state[1:], other[1:])))
            frames += 1
    assert largest <= 1e-9, f"observation changed trajectories by {largest}"
    first = json.loads((Path(first_dir)/"result.json").read_text(encoding="utf-8"))
    second = json.loads((Path(second_dir)/"result.json").read_text(encoding="utf-8"))
    assert first["arrivals"] == second["arrivals"] and first["inserted"] == second["inserted"]
    return dict(frames=frames, maximum_numeric_trajectory_difference=largest, arrivals_equal=True, inserted_equal=True)


def prepare(output):
    output.mkdir(parents=True, exist_ok=False)
    (output/"tasks").mkdir()
    road = RoadModel.read(ASSETS/"l2a.net.xml")
    tasks = generate_tasks(road)
    for task in tasks:
        write_json(output/"tasks"/f'{task["seed"]}.json', task)
        write_routes(task, output/"tasks"/f'{task["seed"]}.rou.xml', ASSETS/"l3_with_hvs.rou.xml")
    version = subprocess.run([str(Path(shutil.which("sumo"))), "--version"], capture_output=True, text=True, check=True).stdout.splitlines()[0]
    assert version.split()[-1] == "1.27.1"
    write_json(output/"protocol.json", dict(sumo=version, methods=METHODS, tasks=40, main_replays=160,
        observation_check_extra_replays=1, demand_window_s=60, clearance_limit_s=120,
        speed_factor_distribution="normc(1,0.1,0.2,2), sampled once per vehicle; vType speedDev=0",
        behavior_switch=False, dt=DT, gate=dict(distance_m=15, buffer_m=2, decel=2.5, lookahead_s=1.5, radius_m=50),
        information="union of current local CAV observations; HDV destination and future trajectory unavailable",
        qpa_tie_break="maximize queue weight, then inclusion of requests ordered by first-request time and vehicle ID",
        qpa_release="vehicle rear clears final internal lane; no grant expiration or timeout fallback",
        qpa_authorized_stall="reported as stationary approach under a retained grant; no causal label for native blocking",
        safety=dict(junction_collisions=True, collision_mingap_factor=0, collision_action="warn", ssm_measures="TTC PET DRAC",
                    ssm_thresholds=[80,80,0], ssm_range_m=100, ssm_extratime_s=5),
        scenario_files=str(ASSETS), task_specs=tasks))
    first = run_episode(output, tasks[0], "R1")
    check_dir = output/"checks"/"observation_off"
    run_episode(output, tasks[0], "R1", False, check_dir)
    comparison = observation_comparison(output/"runs"/str(tasks[0]["seed"])/"R1", check_dir)
    large = run_episode(output, tasks[20], "QPA")
    assert first["configured_count"] == 22 and large["configured_count"] == 44
    write_json(output/"A2_0_checks.json", dict(task_count=40, counts=[22,44], frozen_task_files=True,
        observation_comparison=comparison, instrumented_cases_reused_in_matrix=["91000/R1", "91020/QPA"],
        roster_registration_counts=[first["configured_count"],large["configured_count"]],
        hdv_parameters_constant=True, unit_tests="tests/test_intersection_admission_study.py"))
    print("A2_0", json.dumps(comparison), "registered", first["configured_count"],large["configured_count"], flush=True)


def run_matrix(output, workers):
    assert (output/"A2_0_checks.json").exists()
    protocol = json.loads((output/"protocol.json").read_text(encoding="utf-8"))
    pending, rows = [], []
    for task in protocol["task_specs"]:
        for method in METHODS:
            result = output/"runs"/str(task["seed"])/method/"result.json"
            if result.exists():
                rows.append(json.loads(result.read_text(encoding="utf-8")))
            else:
                pending.append((task, method))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(run_episode, output, task, method): (task["seed"],method) for task,method in pending}
        for future in as_completed(futures):
            row = future.result()
            rows.append(row)
            write_json(output/"results.json", dict(protocol=protocol, results=sorted(rows,key=lambda r:(r["seed"],r["method"]))))
            print("DONE", len(rows), "/160", row["seed"], row["method"], row["team_s"],
                  "complete",row["complete"],"collisions",len(row["collision_records"]),"teleports",len(row["teleports"]), flush=True)
    assert len(rows) == 160
    print("ARTIFACT", output/"results.json", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "run"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    options = parser.parse_args()
    output = options.output_dir.resolve()
    if options.phase == "prepare":
        prepare(output)
    else:
        run_matrix(output, options.workers)


if __name__ == "__main__":
    main()
