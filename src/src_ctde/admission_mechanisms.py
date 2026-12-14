"""Disjoint travel-time and vehicle-level braking audits of admission traces."""

from collections import defaultdict
import gzip
import math
import xml.etree.ElementTree as ET

from .intersection_admission_study import DT, finite_number


TIME_PARTS = ("insertion_s", "upstream_queue_s", "entrance_queue_s", "approach_running_s",
              "zone_wait_s", "zone_running_s", "exit_wait_s", "exit_running_s")


def motion_limits(frames):
    out=dict(command_acceleration_violation_samples=0,command_jerk_violation_samples=0,
             actual_acceleration_violation_samples=0,actual_jerk_violation_samples=0,
             jerk_violation_near_zero_speed_samples=0,maximum_actual_jerk=0.0,
             minimum_actual_acceleration=None,maximum_actual_acceleration=None)
    previous,commands={},{}
    for frame in frames:
        for vehicle,command in frame["commands"].items():
            out["command_acceleration_violation_samples"]+=int(command < -5-1e-8 or command>3+1e-8)
            out["command_jerk_violation_samples"]+=int(abs(command-commands.get(vehicle,0))/DT>10+1e-7)
            commands[vehicle]=command
            state=frame["vehicles"].get(vehicle)
            if state is None:continue
            out["actual_acceleration_violation_samples"]+=int(state[3]<-5-1e-8 or state[3]>3+1e-8)
            out["minimum_actual_acceleration"]=state[3] if out["minimum_actual_acceleration"] is None else min(out["minimum_actual_acceleration"],state[3])
            out["maximum_actual_acceleration"]=state[3] if out["maximum_actual_acceleration"] is None else max(out["maximum_actual_acceleration"],state[3])
            if vehicle in previous:
                jerk=abs(state[3]-previous[vehicle][3])/DT
                out["maximum_actual_jerk"]=max(out["maximum_actual_jerk"],jerk)
                if jerk>10+1e-7:
                    out["actual_jerk_violation_samples"]+=1
                    out["jerk_violation_near_zero_speed_samples"]+=int(state[2]<=.1 or previous[vehicle][2]<=.1)
        previous=frame["vehicles"]
    return out


def phase(state, road, length=5.0):
    lane, position, speed = state[:3]
    if lane in road.incoming:
        if speed <= 0.5:
            return "entrance_queue_s" if road.lengths[lane]-position <= 15.0 else "upstream_queue_s"
        return "approach_running_s"
    in_zone = lane in road.zone or position < length
    if in_zone:
        return "zone_wait_s" if speed <= 0.5 else "zone_running_s"
    return "exit_wait_s" if speed <= 0.5 else "exit_running_s"


def gate_reason(ego, view, destinations, road):
    own = view[ego]
    movement = road.turns[own[0], destinations[ego]]
    reasons = set()
    for vehicle, state in view.items():
        if vehicle == ego or math.dist(own[4:6], state[4:6]) > 50:
            continue
        if state[0] in road.foes[movement]:
            return "occupied_s"
        if (state[0] in road.incoming and state[2] > 0.5
                and (road.lengths[state[0]]-state[1])/state[2] <= 1.5
                and road.incoming[state[0]] & road.priority[movement]):
            actual = road.turns[state[0],destinations[vehicle]]
            if actual in road.priority[movement]:
                reasons.add("actual_priority_s")
            elif actual in road.foes[movement]:
                reasons.add("compat_actual_foe_nonpriority_s")
            else:
                reasons.add("compat_no_actual_foe_s")
    for reason in ("actual_priority_s", "compat_actual_foe_nonpriority_s", "compat_no_actual_foe_s"):
        if reason in reasons:
            return reason
    raise AssertionError("closed R1 gate has no recorded trigger")


def emergency_events(frames, parameters):
    events, active = [], {}
    previous = {}
    for frame in frames:
        time = frame["time"]
        view = frame["vehicles"]
        qualifying = {v for v,s in view.items() if parameters[v]["type"] == "hv_normal"
                      and s[3] <= -parameters[v]["emergencyDecel"]+1e-6}
        for vehicle in list(active):
            if vehicle not in qualifying or time-active[vehicle]["end"] > DT+1e-7:
                events.append(active.pop(vehicle))
        for vehicle in sorted(qualifying):
            state = view[vehicle]
            if vehicle not in active:
                before = previous.get(vehicle,state)
                leaders = [(s[1],v,s) for v,s in previous.items() if v != vehicle and s[0] == before[0] and s[1] > before[1]]
                leader = min(leaders, default=None)
                active[vehicle] = dict(vehicle=vehicle,start=round(time-DT,10),end=time,
                    duration_s=0.0,samples=[],peak_acceleration=state[3],peak_state=state,
                    pre_event_state=before,leader=None if leader is None else leader[1],
                    same_lane_leader_gap_m=None if leader is None else leader[0]-parameters[leader[1]]["length"]-before[1])
            event = active[vehicle]
            event["end"] = time
            event["duration_s"] += DT
            event["samples"].append(time)
            if state[3] < event["peak_acceleration"]:
                event["peak_acceleration"],event["peak_state"] = state[3],state
        previous = view
    events.extend(active.values())
    return sorted(events,key=lambda e:(e["start"],e["vehicle"]))


def audit_frames(task, result, frames, road):
    plans = {v["id"]:v for v in task["vehicles"]}
    parts = {v: dict.fromkeys(TIME_PARTS,0.0) for v in plans}
    for vehicle, inserted in result["inserted"].items():
        parts[vehicle]["insertion_s"] = inserted-plans[vehicle]["depart"]
    gates = dict.fromkeys(("occupied_s","actual_priority_s","compat_actual_foe_nonpriority_s",
                           "compat_no_actual_foe_s","moving_gate_s","stopped_gate_s"),0.0)
    gates["closures"] = sum(e["event"] == "closed" for row in result["entry_exit"].values() for e in row["gate_events"])
    previous, previous_time, seen = {}, 0.0, set()
    destinations = {v:p.get("exit") for v,p in plans.items()}
    for frame in frames:
        time, view = frame["time"], frame["vehicles"]
        for vehicle,state in previous.items():
            end = min(time,result["arrivals"].get(vehicle,time))
            duration = end-previous_time
            assert duration >= -1e-8
            key = phase(state,road,result["vehicle_parameters"][vehicle]["length"])
            parts[vehicle][key] += max(0.0,duration)
        for vehicle in view.keys()-seen:
            prefix = time-result["inserted"][vehicle]
            assert -1e-8 <= prefix <= DT+1e-7
            parts[vehicle]["approach_running_s"] += max(0.0,prefix)
            seen.add(vehicle)
        if result["method"] == "R1":
            for vehicle in frame["gate_closed"]:
                gates[gate_reason(vehicle,previous,destinations,road)] += DT
                gates["moving_gate_s" if previous[vehicle][2] > 0.5 else "stopped_gate_s"] += DT
        previous, previous_time = view,time
    rows=[]
    for vehicle,values in parts.items():
        error=sum(values.values())-result["per_vehicle_s"][vehicle]
        assert abs(error)<1e-7,(vehicle,error)
        rows.append(dict(seed=result["seed"],method=result["method"],count=result["count"],mix=result["mix"],tau=result["tau"],
                         vehicle=vehicle,type=plans[vehicle]["type"],total_s=result["per_vehicle_s"][vehicle],
                         network_s=result["arrivals"][vehicle]-result["inserted"][vehicle],
                         **values,reconstruction_error_s=error))
    events=emergency_events(frames,result["vehicle_parameters"])
    for index,event in enumerate(events):
        event.update(seed=result["seed"],method=result["method"],count=result["count"],mix=result["mix"],tau=result["tau"],event_id=index,
                     location=phase(event["pre_event_state"],road,result["vehicle_parameters"][event["vehicle"]]["length"]))
        state=event["pre_event_state"]
        event["region"]=("entrance" if road.lengths[state[0]]-state[1]<=15 else "upstream") if state[0] in road.incoming else ("conflict_zone" if state[0] in road.zone or state[1]<5 else "exit")
    return rows,events,gates


def ssm_context(events, path, frames):
    categories={"following":{1,2,3,18},"merging":{5,6,7,8,19},"crossing":set(range(9,18))|{111}}
    by_vehicle=defaultdict(list)
    for event in events:
        by_vehicle[event["vehicle"]].append(event)
        event["ssm"]={name:dict(min_ttc_s=None,max_drac_mps2=None,associated_pet_s=None,pairs=set()) for name in categories}
    recorded={round(f["time"],8):f["vehicles"] for f in frames}
    alignment=dict(ssm_to_frame_shift_s=DT,checked_points=0,maximum_shifted_xy_error=0.0,maximum_unshifted_xy_error=0.0)
    with gzip.open(path,"rb") as stream:
        for _,item in ET.iterparse(stream,events=("end",)):
            if item.tag != "conflict":
                continue
            pair=tuple(sorted((item.get("ego"),item.get("foe"))))
            if alignment["checked_points"]<100:
                times=item.find("timeSpan").get("values").split()
                positions=item.find("egoPosition").get("values").split()
                for t,xy in zip(times,positions):
                    if alignment["checked_points"]>=100:
                        break
                    old=recorded.get(round(float(t),8),{}).get(item.get("ego"))
                    new=recorded.get(round(float(t)+DT,8),{}).get(item.get("ego"))
                    if new is None or new[2]<=0.1:
                        continue
                    xy=tuple(map(float,xy.split(',')))
                    alignment["maximum_shifted_xy_error"]=max(alignment["maximum_shifted_xy_error"],math.dist(new[4:6],xy))
                    if old is not None:
                        alignment["maximum_unshifted_xy_error"]=max(alignment["maximum_unshifted_xy_error"],math.dist(old[4:6],xy))
                    alignment["checked_points"]+=1
            relevant=[e for v in pair for e in by_vehicle[v]
                      if float(item.get("begin"))+DT <= e["end"]+1e-8 and float(item.get("end"))+DT >= e["start"]-1e-8]
            if relevant:
                times=[float(t)+DT for t in item.find("timeSpan").get("values").split()]
                kinds=list(map(int,item.find("typeSpan").get("values").split()))
                ttcs=list(map(finite_number,item.find("TTCSpan").get("values").split()))
                dracs=list(map(finite_number,item.find("DRACSpan").get("values").split()))
                pet=item.find("PET")
                pet_value=finite_number(pet.get("value"))
                pet_type=int(pet.get("type","17")) if pet_value is not None else None
                for event in relevant:
                    for category,types in categories.items():
                        indices=[i for i,(t,k) in enumerate(zip(times,kinds)) if event["start"]+1e-8<t<=event["end"]+1e-8 and k in types]
                        if not indices:
                            continue
                        values=event["ssm"][category]
                        values["pairs"].add(pair)
                        for key,fn,data in (("min_ttc_s",min,ttcs),("max_drac_mps2",max,dracs)):
                            values[key]=fn([v for v in [values[key],*(data[i] for i in indices)] if v is not None],default=None)
                        if pet_value is not None and pet_type in types:
                            values["associated_pet_s"]=min((v for v in (values["associated_pet_s"],pet_value) if v is not None),default=None)
            item.clear()
    assert alignment["maximum_shifted_xy_error"]<1e-7,alignment
    for event in events:
        for values in event["ssm"].values():
            values["pairs"]=[list(pair) for pair in sorted(values["pairs"])]
    return alignment
