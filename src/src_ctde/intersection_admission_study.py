"""Frozen route-A traffic tasks, admission rules and evaluation measures."""

from dataclasses import dataclass, field
from collections import defaultdict
from itertools import combinations
from pathlib import Path
import copy
import gzip
import math
import random
import xml.etree.ElementTree as ET

from .environment_contract import EnvironmentContract


DT = 0.1
METHODS = ("R0", "R1-C", "R1", "QPA")


@dataclass(frozen=True)
class Observation:
    lane: str
    position: float
    speed: float
    xy: tuple
    acceleration: float = 0.0
    angle: float = 0.0


@dataclass
class RoadModel:
    lengths: dict
    limits: dict
    foes: dict
    priority: dict
    incoming: dict
    turns: dict
    zone: set
    route_options: list

    @classmethod
    def read(cls, path):
        net = ET.parse(path).getroot()
        center = net.find("junction[@id='center']")
        assert center.get("type") == "right_before_left"
        internal = center.get("intLanes").split()
        foes, priority = {}, {}
        for row in center.findall("request"):
            movement = internal[int(row.get("index"))]
            foes[movement] = {lane for i, lane in enumerate(internal) if row.get("foes")[-1-i] == "1"}
            priority[movement] = {lane for i, lane in enumerate(internal) if row.get("response")[-1-i] == "1"}
        assert all(u in foes[v] for u, values in foes.items() for v in values)
        zone = {lane.get("id") for edge in net.findall("edge") if edge.get("id").startswith(":center") for lane in edge.findall("lane")}
        assert zone == set(internal)
        incoming, turns, options = {}, {}, []
        for row in net.findall("connection"):
            if row.get("via") not in zone:
                continue
            lane = row.get("from") + "_" + row.get("fromLane")
            movement = row.get("via")
            incoming.setdefault(lane, set()).add(movement)
            turns[lane, row.get("to")] = movement
            if row.get("dir") in {"s", "l", "r"}:
                options.append(dict(origin=row.get("from"), lane=lane, exit=row.get("to"), direction=row.get("dir")))
        lanes = net.findall("edge/lane")
        return cls({l.get("id"): float(l.get("length")) for l in lanes},
                   {l.get("id"): float(l.get("speed")) for l in lanes},
                   foes, priority, incoming, turns, zone, options)

    def gate(self, ego, view, destinations, zone_m=15.0, lookahead_s=1.5):
        own = view[ego]
        if own.lane not in self.incoming or self.lengths[own.lane] - own.position > zone_m:
            return False
        movement = self.turns[own.lane, destinations[ego]]
        for other, state in view.items():
            if other == ego or math.dist(own.xy, state.xy) > 50.0:
                continue
            if state.lane in self.foes[movement]:
                return True
            if (state.lane in self.incoming and state.speed > 0.5
                    and (self.lengths[state.lane] - state.position) / state.speed <= lookahead_s
                    and self.incoming[state.lane] & self.priority[movement]):
                return True
        return False


def allocation(count, proportions):
    exact = [count * x for x in proportions]
    result = [math.floor(x) for x in exact]
    order = sorted(range(len(result)), key=lambda i: (-(exact[i]-result[i]), i))
    for i in order[:count-sum(result)]:
        result[i] += 1
    return result


def generate_task(road, seed, count, mix, tau):
    rng = random.Random(seed)
    origins = sorted({r["origin"] for r in road.route_options})
    rng.shuffle(origins)
    sources = [origin for origin, number in zip(origins, allocation(count, [0.25]*4)) for _ in range(number)]
    proportions = (0.70, 0.15, 0.15) if mix == "straight" else (0.40, 0.30, 0.30)
    directions = [direction for direction, number in zip(("s", "l", "r"), allocation(count, proportions)) for _ in range(number)]
    kinds = ["cav"] * (count*7//11) + ["hv_normal"] * (count*4//11)
    rng.shuffle(sources)
    rng.shuffle(directions)
    rng.shuffle(kinds)
    vehicles, counters = [], defaultdict(int)
    for origin, direction, kind in zip(sources, directions, kinds):
        options = [r for r in road.route_options if r["origin"] == origin and r["direction"] == direction]
        option = rng.choice(options)
        prefix = "cav" if kind == "cav" else "hv"
        vehicle = f"{prefix}_{counters[kind]}"
        counters[kind] += 1
        factor = rng.gauss(1.0, 0.1)
        while not 0.2 <= factor <= 2.0:
            factor = rng.gauss(1.0, 0.1)
        vehicles.append(dict(id=vehicle, type=kind, depart=round(rng.uniform(0, 59.9), 1),
                             origin=origin, lane=option["lane"], exit=option["exit"],
                             direction=direction, speed_factor=factor))
    vehicles.sort(key=lambda row: (row["depart"], row["id"]))
    return dict(seed=seed, count=count, mix=mix, tau=tau, vehicles=vehicles,
                end_time=round(max(v["depart"] for v in vehicles)+120.0, 1))


def generate_tasks(road):
    tasks = []
    for count in (22, 44):
        for mix in ("straight", "turning"):
            for tau in (1.0, 1.3):
                for _ in range(5):
                    tasks.append(generate_task(road, 91000+len(tasks), count, mix, tau))
    return tasks


def write_routes(task, path, template):
    root = ET.Element("routes")
    for original in ET.parse(template).getroot().findall("vType"):
        typ = copy.deepcopy(original)
        typ.set("speedDev", "0")
        if typ.get("id") == "hv_normal":
            typ.set("tau", str(task["tau"]))
        root.append(typ)
    for plan in task["vehicles"]:
        row = ET.SubElement(root, "vehicle", id=plan["id"], type=plan["type"],
                            depart=str(plan["depart"]), departPos="0", departSpeed="8.0",
                            departLane=plan["lane"].rsplit("_", 1)[1], speedFactor=str(plan["speed_factor"]))
        ET.SubElement(row, "route", edges=f'{plan["origin"]} {plan["exit"]}')
    ET.indent(root)
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


@dataclass
class QueuePriorityAdmission:
    road: RoadModel
    grants: dict = field(default_factory=dict)
    first_request: dict = field(default_factory=dict)
    requests: set = field(default_factory=set)
    events: list = field(default_factory=list)

    def request_distance(self, vehicle, state):
        return 15.0

    def update(self, view, cavs, destinations, time):
        for vehicle in list(self.grants):
            state = view.get(vehicle)
            if state is None or (state.lane not in self.road.incoming and state.lane not in self.road.zone and state.position >= 5.0):
                self.events.append(dict(time=time, vehicle=vehicle, event="release"))
                del self.grants[vehicle]
        heads = {}
        for vehicle, state in view.items():
            if state.lane in self.road.incoming:
                if state.lane not in heads or (state.position, vehicle) > (view[heads[state.lane]].position, heads[state.lane]):
                    heads[state.lane] = vehicle
        self.requests = {v for v in cavs if v in view and heads.get(view[v].lane) == v
                         and self.road.lengths[view[v].lane]-view[v].position <= self.request_distance(v,view[v])}
        for vehicle in sorted(self.requests):
            if vehicle not in self.first_request:
                self.first_request[vehicle] = time
                self.events.append(dict(time=time, vehicle=vehicle, event="request"))
        candidates = sorted(self.requests-self.grants.keys(), key=lambda v: (self.first_request[v], v))
        movements = {v: self.road.turns[view[v].lane, destinations[v]] for v in candidates}
        candidates = [v for v in candidates if not any(m in self.road.foes[movements[v]] for m in self.grants.values())]
        weights = {v: sum(s.lane == view[v].lane and s.speed <= 0.5 and math.dist(s.xy, view[v].xy) <= 50
                          for s in view.values()) for v in candidates}
        best, best_key = (), (-1, ())
        for size in range(1, len(candidates)+1):
            for subset in combinations(candidates, size):
                if any(movements[a] in self.road.foes[movements[b]] for a, b in combinations(subset, 2)):
                    continue
                key = (sum(weights[v] for v in subset), tuple(int(v in subset) for v in candidates))
                if key > best_key:
                    best, best_key = subset, key
        for vehicle in best:
            self.grants[vehicle] = movements[vehicle]
            self.events.append(dict(time=time, vehicle=vehicle, event="grant", queue_weight=weights[vehicle]))


def control_commands(method, road, view, cavs, destinations, previous, qpa, time,
                     zone_m=15.0, lookahead_s=1.5):
    if method == "R0":
        return {}, set(), {}
    active = sorted(cavs & view.keys())
    if method == "QPA":
        qpa.update(view, cavs, destinations, time)
        closed = qpa.requests-qpa.grants.keys()
    else:
        closed = {v for v in active if method == "R1" and road.gate(v, view, destinations, zone_m, lookahead_s)}
    normalized = []
    targets = {}
    for vehicle in active:
        state = view[vehicle]
        desired = road.limits[state.lane]
        if vehicle in closed:
            desired = min(desired, math.sqrt(5.0*max(0.0, road.lengths[state.lane]-state.position-2.0)))
        targets[vehicle] = desired
        acceleration = max(-5.0, min(3.0, desired-state.speed))
        normalized.append(((acceleration-1.0)/6.0, 0.0))
    if not active:
        return {}, set(closed), targets
    actual, _ = EnvironmentContract().prepare_paired_actions(normalized, [previous[v] for v in active], 0)
    return {v: command[0] for v, command in zip(active, actual)}, set(closed), targets


def travel_costs(task, arrivals, inserted, end_time):
    plans = {v["id"]: v for v in task["vehicles"]}
    complete = plans.keys() <= arrivals.keys()
    times = {v: arrivals[v]-plans[v]["depart"] for v in arrivals}
    return dict(complete=complete, missing=sorted(plans.keys()-arrivals.keys()),
                arrivals=arrivals, inserted=inserted, per_vehicle_s=times,
                insertion_wait_s={v: inserted[v]-plans[v]["depart"] for v in inserted},
                team_s=sum(times.values()) if complete else None,
                cav_s=sum(times[v] for v in times if plans[v]["type"] == "cav") if complete else None,
                hdv_s=sum(times[v] for v in times if plans[v]["type"] == "hv_normal") if complete else None,
                censored_vehicle_seconds=sum(max(0.0, min(arrivals.get(v, end_time), end_time)-p["depart"]) for v, p in plans.items()))


def qpa_execution_audit(result):
    intervals = defaultdict(list)
    for event in result["qpa_events"]:
        if event["event"] == "grant":
            intervals[event["vehicle"]].append([event["time"], math.inf])
        elif event["event"] == "release":
            intervals[event["vehicle"]][-1][1] = event["time"]
    entered = [(v,e["entry"]) for v,e in result["entry_exit"].items()
               if result["vehicle_parameters"].get(v,{}).get("type") == "cav" and e["entry"] is not None]
    ungranted = [dict(vehicle=v,entry=t) for v,t in entered
                 if not any(start <= t < end for start,end in intervals[v])]
    return dict(cav_entries=len(entered), ungranted_entries=ungranted,
                authorization_enforced_at_entry=not ungranted)


def finite_number(value):
    if value in (None, "NA", "nan", "inf", "-inf"):
        return None
    x = float(value)
    return x if math.isfinite(x) else None


def ssm_metrics(path):
    categories = {"following": {1, 2, 3, 18}, "merging": {5, 6, 7, 8, 19},
                  "crossing": set(range(9, 18)) | {111}}
    grouped = defaultdict(list)
    raw = 0
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rb") as stream:
        for _, item in ET.iterparse(stream, events=("end",)):
            if item.tag != "conflict":
                continue
            raw += 1
            pair = tuple(sorted((item.get("ego"), item.get("foe"))))
            kinds = [int(v) for v in item.find("typeSpan").get("values").split()]
            ttcs = [finite_number(v) for v in item.find("TTCSpan").get("values").split()]
            dracs = [finite_number(v) for v in item.find("DRACSpan").get("values").split()]
            assert len(kinds) == len(ttcs) == len(dracs)
            for name, types in categories.items():
                indices = [i for i, kind in enumerate(kinds) if kind in types]
                if not indices:
                    continue
                ttc = min((ttcs[i] for i in indices if ttcs[i] is not None), default=None)
                drac = max((dracs[i] for i in indices if dracs[i] is not None), default=None)
                pet_element = item.find("PET")
                pet = finite_number(pet_element.get("value"))
                if pet is not None and int(pet_element.get("type", "17")) not in types:
                    pet = None
                grouped[name, pair].append(dict(begin=float(item.get("begin")), end=float(item.get("end")), ttc=ttc, pet=pet, drac=drac))
            item.clear()
    output = {"raw_directional_records": raw}
    for category in categories:
        rows = []
        for (name, pair), records in grouped.items():
            if name != category:
                continue
            merged = []
            for row in sorted(records, key=lambda r: r["begin"]):
                if merged and row["begin"] <= merged[-1]["end"]+1e-8:
                    old = merged[-1]
                    old["end"] = max(old["end"], row["end"])
                    for key, fn in (("ttc", min), ("pet", min), ("drac", max)):
                        old[key] = fn((v for v in (old[key], row[key]) if v is not None), default=None)
                else:
                    merged.append({"pair": list(pair), **row})
            rows.extend(merged)
        def below(row, key, threshold):
            return row[key] is not None and row[key] < threshold-1e-8
        def above(row, key, threshold):
            return row[key] is not None and row[key] > threshold+1e-8
        output[category] = dict(encounters=len(rows),
            alerts=sum(below(r, "ttc", 3.0) or below(r, "pet", 2.0) or above(r, "drac", 3.0) for r in rows),
            ttc_below_1_5=sum(below(r, "ttc", 1.5) for r in rows),
            drac_above_4_5=sum(above(r, "drac", 4.5) for r in rows),
            min_ttc_s=min((r["ttc"] for r in rows if r["ttc"] is not None), default=None),
            min_pet_s=min((r["pet"] for r in rows if r["pet"] is not None), default=None),
            max_drac_mps2=max((r["drac"] for r in rows if r["drac"] is not None), default=None),
            defined_ttc=sum(r["ttc"] is not None for r in rows),
            defined_pet=sum(r["pet"] is not None for r in rows),
            defined_drac=sum(r["drac"] is not None for r in rows), encounters_detail=rows)
    return output
