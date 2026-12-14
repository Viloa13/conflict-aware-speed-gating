"""Continuous-history longitudinal jerk and command-response diagnostics."""

from collections import Counter, defaultdict
import math

from .intersection_admission_study import DT


ATTRIBUTIONS=("additional_restriction_present","additional_restriction_release",
              "zero_speed_floor_consistent","native_control_without_external_command",
              "command_change_over_limit","unresolved")


def quantile(values,p):
    if not values:return None
    values=sorted(values)
    position=(len(values)-1)*p
    low=int(position)
    high=min(low+1,len(values)-1)
    return values[low]+(position-low)*(values[high]-values[low])


def distribution(values):
    return {"p50":quantile(values,.5),"p90":quantile(values,.9),"p95":quantile(values,.95),
            "p99":quantile(values,.99),"max":max(values,default=None)}


def execution_audit(frames,parameters,seed,method):
    samples=defaultdict(list)
    violations=Counter()
    attribution=defaultdict(Counter)
    active,events={},[]
    previous,prior_acceleration,prior_response={},{},{}
    previous_time=None
    acceleration_error=0.0
    gap_frames=0
    births=0
    for frame in frames:
        time=frame["time"]
        view=frame["vehicles"]
        continuous=previous_time is not None and abs(time-previous_time-DT)<=1e-7
        if previous_time is not None and not continuous:gap_frames+=1
        current_acceleration,current_response={},{}
        exceed=set()
        births+=len(view.keys()-previous.keys())
        for vehicle,state in view.items():
            if not continuous or vehicle not in previous:continue
            before=previous[vehicle]
            actual=(state[2]-before[2])/DT
            acceleration_error=max(acceleration_error,abs(actual-state[3]))
            current_acceleration[vehicle]=actual
            command=frame["commands"].get(vehicle)
            response=dict(restricted=False,floor=False,command=command)
            if command is not None:
                assert abs(frame["control_time"]-previous_time)<1e-7
                raw_speed=before[2]+command*DT
                predicted=max(0.0,raw_speed)
                response["restricted"]=state[2]<predicted-1e-7
                response["floor"]=raw_speed<0 and abs(state[2]-predicted)<1e-7
            current_response[vehicle]=response
            if vehicle not in prior_acceleration:continue
            jerk=(actual-prior_acceleration[vehicle])/DT
            value=abs(jerk)
            samples[vehicle].append(value)
            if value<=10+1e-7:continue
            exceed.add(vehicle)
            violations[vehicle]+=1
            prior=prior_response[vehicle]
            if command is None:
                cause="native_control_without_external_command"
            elif response["restricted"]:
                cause="additional_restriction_present"
            elif prior["restricted"]:
                cause="additional_restriction_release"
            elif response["floor"] or prior["floor"]:
                cause="zero_speed_floor_consistent"
            elif prior["command"] is not None and abs(command-prior["command"])/DT>10+1e-7:
                cause="command_change_over_limit"
            else:
                cause="unresolved"
            attribution[vehicle][cause]+=1
            if vehicle not in active:
                active[vehicle]=dict(seed=seed,method=method,vehicle=vehicle,type=parameters[vehicle]["type"],
                    start=round(time-DT,10),end=time,duration_s=0.0,samples=0,peak_abs_jerk=value,
                    peak_signed_jerk=jerk,peak_time=time,peak_lane=state[0],attribution=Counter())
            event=active[vehicle]
            event["end"]=time
            event["duration_s"]+=DT
            event["samples"]+=1
            event["attribution"][cause]+=1
            if value>event["peak_abs_jerk"]:
                event.update(peak_abs_jerk=value,peak_signed_jerk=jerk,peak_time=time,peak_lane=state[0])
        for vehicle in list(active):
            if vehicle not in exceed:
                events.append(active.pop(vehicle))
        previous,previous_time=view,time
        prior_acceleration,prior_response=current_acceleration,current_response
    events.extend(active.values())
    event_counts=Counter(e["vehicle"] for e in events)
    vehicles=[]
    by_type=defaultdict(list)
    for vehicle,params in parameters.items():
        values=samples[vehicle]
        by_type[params["type"]].extend(values)
        vehicles.append(dict(seed=seed,method=method,vehicle=vehicle,type=params["type"],
            valid_jerk_samples=len(values),valid_duration_s=len(values)*DT,
            exceed_samples=violations[vehicle],exceed_duration_s=violations[vehicle]*DT,
            exceed_events=event_counts[vehicle],peak_abs_jerk=max(values,default=None),
            median_abs_jerk=quantile(values,.5),p95_abs_jerk=quantile(values,.95),
            attribution={key:attribution[vehicle][key] for key in ATTRIBUTIONS}))
    return dict(vehicles=vehicles,events=events,samples_by_type=dict(by_type),
                acceleration_consistency_max_error=acceleration_error,gap_frames=gap_frames,births=births)


def summarize_execution(vehicles,events,samples):
    count=len(vehicles)
    valid=sum(v["valid_jerk_samples"] for v in vehicles)
    n=sum(v["exceed_samples"] for v in vehicles)
    return dict(vehicles=count,vehicles_with_valid_history=sum(v["valid_jerk_samples"]>0 for v in vehicles),
        vehicles_exceeding=sum(v["exceed_samples"]>0 for v in vehicles),
        vehicle_fraction_exceeding=sum(v["exceed_samples"]>0 for v in vehicles)/count if count else None,
        valid_samples=valid,exceed_samples=n,valid_vehicle_seconds=valid*DT,
        exceed_vehicle_seconds=n*DT,exceed_time_fraction=n/valid if valid else None,
        exceed_events=len(events),max_event_duration_s=max((e["duration_s"] for e in events),default=0),
        abs_jerk_distribution=distribution(samples),
        vehicle_peak_distribution=distribution([v["peak_abs_jerk"] for v in vehicles if v["peak_abs_jerk"] is not None]),
        attribution_samples={key:sum(v["attribution"][key] for v in vehicles) for key in ATTRIBUTIONS})
