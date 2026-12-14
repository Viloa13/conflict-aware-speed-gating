"""Spatial speed moderation on the final 15 m of each approach."""

import math

from src.src_ctde.environment_contract import EnvironmentContract


def moderation_commands(method, road, view, cavs, destinations, previous, qpa, time):
    active = sorted(cavs & view.keys())
    moderated = set()
    targets = {}
    actions = []
    for vehicle in active:
        state = view[vehicle]
        target = road.limits[state.lane]
        if state.lane in road.incoming:
            distance = road.lengths[state.lane] - state.position
            if distance <= 15.0:
                target = min(target, max(5.5, math.sqrt(5.0 * max(0.0, distance - 2.0))))
                moderated.add(vehicle)
        targets[vehicle] = target
        acceleration = max(-5.0, min(3.0, target - state.speed))
        actions.append(((acceleration - 1.0) / 6.0, 0.0))
    if not active:
        return {}, moderated, targets
    applied, _ = EnvironmentContract().prepare_paired_actions(actions, [previous[v] for v in active], 0)
    return {v: command[0] for v, command in zip(active, applied)}, moderated, targets
