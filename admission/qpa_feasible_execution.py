"""Queue-priority admission with anticipatory jerk-limited holding."""

import math

from .environment_contract import EnvironmentContract
from .intersection_admission_study import DT, QueuePriorityAdmission


BRAKING_DECEL = 2.5
BUFFER = 2.0


def braking_distance(speed, acceleration):
    distance=0.0
    while speed>0 or acceleration>0:
        acceleration=max(-BRAKING_DECEL,acceleration-10.0*DT)
        speed=max(0.0,speed+acceleration*DT)
        distance+=speed*DT
    return distance


def cruise_acceleration(state, limit, previous):
    raw=max(-5.0,min(3.0,limit-state.speed))
    return max(previous-1.0,min(previous+1.0,raw))


class FeasibleQueuePriorityAdmission(QueuePriorityAdmission):
    def __init__(self,road):
        super().__init__(road)
        self.armed=set()
        self.arming_records=[]
        self.infeasible_arming=[]

    def request_distance(self,vehicle,state):
        return math.inf if vehicle in self.armed else 15.0

    def prepare_holding(self,view,cavs,previous,time):
        for vehicle in sorted(cavs & view.keys()):
            state=view[vehicle]
            if state.lane not in self.road.incoming or vehicle in self.grants:
                self.armed.discard(vehicle)
                continue
            current_stop=braking_distance(state.speed,max(previous[vehicle],state.acceleration))
            cruise=cruise_acceleration(state,self.road.limits[state.lane],previous[vehicle])
            next_speed=max(0.0,state.speed+cruise*DT)
            wait_then_stop=next_speed*DT+braking_distance(next_speed,cruise)
            trigger=max(15.0,BUFFER+max(current_stop,wait_then_stop))
            distance=self.road.lengths[state.lane]-state.position
            if distance<=trigger and vehicle not in self.armed:
                self.armed.add(vehicle)
                record=dict(time=time,vehicle=vehicle,distance_m=distance,speed=state.speed,
                            required_braking_distance_m=current_stop,trigger_distance_m=trigger,
                            feasible=distance>=BUFFER+current_stop-1e-8)
                self.arming_records.append(record)
                if not record["feasible"]:
                    self.infeasible_arming.append(record)


def feasible_commands(method,road,view,cavs,destinations,previous,qpa,time):
    assert method=="QPA-v2"
    qpa.prepare_holding(view,cavs,previous,time)
    qpa.update(view,cavs,destinations,time)
    closed=qpa.armed-qpa.grants.keys()
    active=sorted(cavs & view.keys())
    actions,targets=[],{}
    for vehicle in active:
        state=view[vehicle]
        desired=road.limits[state.lane]
        acceleration=max(-5.0,min(3.0,desired-state.speed))
        if vehicle in closed:
            desired=0.0
            acceleration=-BRAKING_DECEL
        targets[vehicle]=desired
        actions.append(((acceleration-1.0)/6.0,0.0))
    if not active:
        return {},set(closed),targets
    actual,_=EnvironmentContract().prepare_paired_actions(actions,[previous[v] for v in active],0)
    return {v:a[0] for v,a in zip(active,actual)},set(closed),targets
