"""Aligned gate execution and paired passage events from archived trajectories."""

from collections import defaultdict
import math

from .intersection_admission_study import DT, Observation, control_commands


def stopping_distance(speed, previous_command):
    """Fastest external braking benchmark with the existing command ramp."""
    distance = 0.0
    while speed > 1e-10:
        previous_command = max(-5.0, previous_command-10*DT)
        speed = max(0.0, speed+previous_command*DT)
        distance += speed*DT
    return distance


def order_sign(first, second):
    if abs(first-second) <= DT+1e-7:
        return 0
    return -1 if first < second else 1


def final_release(sequence, incoming):
    stopped = [i for i, (_, s) in enumerate(sequence) if s[0] in incoming and s[2] <= .5]
    if not stopped:
        return None
    index = stopped[-1]+1
    if len(sequence)-index < 3 or any(sequence[index+k][1][2] <= .5 for k in range(3)):
        return None
    times = [sequence[index+k][0] for k in range(3)]
    if all(abs(times[k+1]-times[k]-DT) < 1e-7 for k in range(2)):
        return times[0]
    return None


def histories(frames):
    out = defaultdict(list)
    for frame in frames:
        for vehicle, state in frame['vehicles'].items():
            out[vehicle].append((frame['time'], state))
    return out


def execution_events(frames, road, parameters):
    active, first, episodes = {}, {}, []
    previous, previous_commands = {}, {}
    totals = dict(valid_intervals=0, closed_intervals=0, restricted_intervals=0,
                  closed_restricted_intervals=0, command_prediction_equal_intervals=0,
                  faster_than_command_intervals=0, raw_abs_accel_error_sum=0.0,
                  floored_abs_accel_error_sum=0.0, max_abs_accel_error=0.0,
                  closed_command_changed_intervals=0, closed_target_reduced_intervals=0)
    previous_time = None
    for frame in frames:
        now, control = frame['time'], frame['control_time']
        view, closed = frame['vehicles'], set(frame['gate_closed'])
        if previous_time is not None:
            assert abs(control-previous_time) < 1e-7
            assert abs(now-control-DT) < 1e-7
        for vehicle in list(active):
            if vehicle not in closed:
                active[vehicle]['release_time'] = control
                active[vehicle]['release_after_entry'] = previous.get(vehicle, [''])[0] not in road.incoming
                episodes.append(active.pop(vehicle))
        for vehicle in closed:
            before = previous[vehicle]
            if vehicle not in active:
                d = road.lengths[before[0]]-before[1]
                active[vehicle] = dict(vehicle=vehicle, activation_time=control,
                    activation_distance_m=d, activation_speed_mps=before[2],
                    previous_command_mps2=previous_commands.get(vehicle, 0.0),
                    activation_target_mps=frame['targets'][vehicle], activation_command_mps2=frame['commands'][vehicle],
                    activation_actual_accel_mps2=(view[vehicle][2]-before[2])/DT,
                    duration_s=0.0, min_speed_mps=before[2], min_speed_distance_m=d,
                    entry_while_closed=False, release_time=None, release_after_entry=False,
                    command_changed_intervals=0)
                first.setdefault(vehicle, active[vehicle])
            event = active[vehicle]
            event['duration_s'] += DT
            after = view[vehicle]
            if after[0] in road.incoming and after[2] < event['min_speed_mps']:
                event['min_speed_mps'] = after[2]
                event['min_speed_distance_m'] = road.lengths[after[0]]-after[1] if after[0] in road.incoming else None
            if before[0] in road.incoming and after[0] in road.zone:
                event['entry_while_closed'] = True
        for vehicle, command in frame['commands'].items():
            if vehicle not in previous or vehicle not in view:
                continue
            before, after = previous[vehicle], view[vehicle]
            actual = (after[2]-before[2])/DT
            prediction = max(0.0, before[2]+command*DT)
            effective = (prediction-before[2])/DT
            error = actual-effective
            totals['valid_intervals'] += 1
            totals['raw_abs_accel_error_sum'] += abs(actual-command)
            totals['floored_abs_accel_error_sum'] += abs(error)
            totals['max_abs_accel_error'] = max(totals['max_abs_accel_error'], abs(error))
            totals['restricted_intervals'] += error < -1e-5
            totals['command_prediction_equal_intervals'] += abs(error) <= 1e-5
            totals['faster_than_command_intervals'] += error > 1e-5
            if vehicle in closed:
                totals['closed_intervals'] += 1
                totals['closed_restricted_intervals'] += error < -1e-5
                cruise_raw = max(-5.0, min(3.0, road.limits[before[0]]-before[2])) if hasattr(road, 'limits') else 3
                prior = previous_commands.get(vehicle, 0.0)
                cruise = max(prior-1.0, min(prior+1.0, cruise_raw))
                changed = command < cruise-1e-7
                totals['closed_command_changed_intervals'] += changed
                totals['closed_target_reduced_intervals'] += frame['targets'][vehicle] < (road.limits[before[0]] if hasattr(road, 'limits') else math.inf)-1e-7
                active[vehicle]['command_changed_intervals'] += changed
        previous, previous_time = view, now
        previous_commands.update(frame['commands'])
    assert not active, 'gate episode lacks an observed release'
    rows = []
    for vehicle, event in first.items():
        distance, speed = event['activation_distance_m'], event['activation_speed_mps']
        available = max(0, distance-2)
        row = dict(vehicle=vehicle, activation_time=event['activation_time'],
            activation_distance_m=distance, activation_speed_mps=speed,
            activation_target_mps=event['activation_target_mps'],
            activation_command_mps2=event['activation_command_mps2'],
            activation_actual_accel_mps2=event['activation_actual_accel_mps2'],
            previous_command_mps2=event['previous_command_mps2'], available_distance_m=available,
            envelope_stop_distance_m=speed*speed/5, instant_max_stop_distance_m=speed*speed/10,
            ramp_stop_distance_m=stopping_distance(speed, event['previous_command_mps2']),
            first_episode_duration_s=event['duration_s'], first_release_time=event['release_time'],
            first_episode_min_speed_mps=event['min_speed_mps'],
            min_speed_distance_m=event['min_speed_distance_m'],
            initially_queued=speed <= .5, first_episode_near_stop=event['min_speed_mps'] <= .5,
            first_episode_stop=event['min_speed_mps'] <= .1,
            first_episode_moving_slowdown=event['min_speed_mps'] > .5 and speed-event['min_speed_mps'] >= .5,
            first_episode_changed_commands=event['command_changed_intervals'],
            release_after_entry=event['release_after_entry'],
            entry_while_closed=any(e['entry_while_closed'] for e in episodes if e['vehicle'] == vehicle))
        for label in ['envelope', 'instant_max', 'ramp']:
            row[f'{label}_unreachable'] = row[f'{label}_stop_distance_m'] > available+1e-7
        rows.append(row)
    return rows, episodes, totals


def validate_controller(task, result, frames, road):
    cavs = {v['id'] for v in task['vehicles'] if v['type'] == 'cav'}
    destinations = {v['id']: v['exit'] for v in task['vehicles']}
    previous_commands = dict.fromkeys(cavs, 0.0)
    previous = {}
    transitions = defaultdict(list)
    last_closed = set()
    max_command_error, max_target_error, max_acceleration_error = 0.0, 0.0, 0.0
    entries = {}
    for frame in frames:
        view = {v: Observation(s[0], s[1], s[2], tuple(s[4:6]), s[3], s[6]) for v, s in previous.items()}
        commands, closed, targets = control_commands('R1', road, view, cavs, destinations, previous_commands, None, frame['control_time'])
        assert closed == set(frame['gate_closed'])
        assert commands.keys() == frame['commands'].keys()
        for v, a in commands.items():
            max_command_error = max(max_command_error, abs(a-frame['commands'][v]))
            max_target_error = max(max_target_error, abs(targets[v]-frame['targets'][v]))
        for v in closed-last_closed:
            transitions[v].append(dict(time=frame['control_time'], event='closed'))
        for v in last_closed-closed:
            transitions[v].append(dict(time=frame['control_time'], event='open'))
        for v, s in frame['vehicles'].items():
            if s[0] in road.zone:
                entries.setdefault(v, frame['time'])
            if v in previous:
                max_acceleration_error = max(max_acceleration_error, abs((s[2]-previous[v][2])/DT-s[3]))
        previous, last_closed = frame['vehicles'], closed
        previous_commands.update(frame['commands'])
    assert max_command_error < 1e-8 and max_target_error < 1e-8
    for v, e in result['entry_exit'].items():
        assert transitions[v] == e['gate_events']
        assert entries.get(v) == e['entry']
    return dict(command_max_error=max_command_error, target_max_error=max_target_error,
                acceleration_max_error=max_acceleration_error, transitions_and_entries_match=True)


def triggers(vehicle, view, destinations, road):
    own = view[vehicle]
    movement = road.turns[own[0], destinations[vehicle]]
    out = []
    for other, state in view.items():
        if other == vehicle or math.dist(own[4:6], state[4:6]) > 50:
            continue
        occupied = state[0] in road.foes[movement]
        compatible = (state[0] in road.incoming and state[2] > .5
            and (road.lengths[state[0]]-state[1])/state[2] <= 1.5
            and bool(road.incoming[state[0]] & road.priority[movement]))
        if occupied or compatible:
            actual = state[0] if state[0] in road.zone else road.turns[state[0], destinations[other]]
            out.append((other, 'occupied' if occupied else 'approaching', actual in road.foes[movement]))
    return out


def paired_events(task, r1, cruise, frames, cruise_frames, road):
    plans = {v['id']: v for v in task['vehicles']}
    dest = {v: p['exit'] for v, p in plans.items()}
    movement = {v: road.turns[p['lane'], p['exit']] for v, p in plans.items()}
    hs, cs = histories(frames), histories(cruise_frames)
    releases = {method: {v: final_release(h, road.incoming) for v, h in hist.items()}
                for method, hist in [('R1', hs), ('R1-C', cs)]}
    snapshots = {round(f['time'], 7): f['vehicles'] for f in frames}
    release_followers = {}
    for h, p in plans.items():
        release = releases['R1'].get(h)
        if p['type'] == 'cav' or release is None:
            continue
        t = round(release-DT, 7)
        snap = snapshots[t]
        state = snap[h]
        assert state[2] <= .5
        behind = [(s[1], v, s) for v, s in snap.items()
                  if v != h and s[0] == state[0] and s[1] < state[1]]
        follower = max(behind, default=None)
        if follower is not None and follower[2][2] <= .5:
            release_followers[h] = dict(vehicle=follower[1], time=t)
    gate_links, trigger_rows = {}, []
    previous = {}
    for frame in frames:
        t = frame['control_time']
        for c in frame['gate_closed']:
            for h, kind, actual_foe in triggers(c, previous, dest, road):
                if plans[h]['type'] == 'cav':
                    continue
                trigger_rows.append(dict(time=t, cav=c, hdv=h, kind=kind, actual_foe=actual_foe))
                if actual_foe and r1['entry_exit'][h]['entry'] > t+1e-7 and r1['entry_exit'][c]['entry'] > t+1e-7:
                    candidates = [(s[1], v, s) for v, s in previous.items()
                                  if v != h and s[0] == previous[h][0] and s[1] < previous[h][1]]
                    follower = max(candidates, default=None)
                    gate_links.setdefault((c, h), dict(trigger_time=t, follower=follower[1] if follower else None,
                        follower_stationary=follower is not None and follower[2][2] <= .5,
                        cav_speed_at_trigger=previous[c][2], hdv_speed_at_trigger=previous[h][2]))
        previous = frame['vehicles']
    pairs = []
    for c, p in plans.items():
        if p['type'] != 'cav':
            continue
        for h, hp in plans.items():
            if hp['type'] == 'cav' or movement[h] not in road.foes[movement[c]]:
                continue
            ce, he = r1['entry_exit'][c], r1['entry_exit'][h]
            cc, hc = cruise['entry_exit'][c], cruise['entry_exit'][h]
            if (c, h) not in gate_links and min(abs(ce['entry']-he['entry']), abs(cc['entry']-hc['entry'])) > 10:
                continue
            a, b = order_sign(ce['entry'], he['entry']), order_sign(cc['entry'], hc['entry'])
            link = gate_links.get((c, h), {})
            f = link.get('follower')
            fr, fc = releases['R1'].get(f), releases['R1-C'].get(f)
            row = dict(cav=c, hdv=h, cav_movement=movement[c], hdv_movement=movement[h],
                r1_cav_entry=ce['entry'], cruise_cav_entry=cc['entry'],
                r1_hdv_entry=he['entry'], cruise_hdv_entry=hc['entry'],
                r1_hdv_clear=he['clear'], cruise_hdv_clear=hc['clear'],
                cav_entry_delta_s=ce['entry']-cc['entry'], hdv_entry_delta_s=he['entry']-hc['entry'],
                hdv_clear_delta_s=he['clear']-hc['clear'], gate_linked=bool(link),
                r1_order=a, cruise_order=b, order_reversal=a*b == -1,
                cav_yields_order=a == 1 and b == -1,
                follower=f, follower_stationary=link.get('follower_stationary', False),
                trigger_time=link.get('trigger_time'), r1_follower_release=fr, cruise_follower_release=fc,
                follower_release_delta_s=None if fr is None or fc is None else fr-fc)
            row['delayed_cav_advanced_hdv'] = row['cav_entry_delta_s'] >= .5-1e-7 and row['hdv_entry_delta_s'] <= -.5+1e-7
            row['linked_timing_pattern'] = (row['gate_linked'] and row['cav_yields_order']
                and row['delayed_cav_advanced_hdv'] and row['follower_stationary']
                and fr is not None and fc is not None and fr >= link['trigger_time']
                and fr-fc <= -.5+1e-7)
            follow = release_followers.get(h)
            fv = follow['vehicle'] if follow else None
            frr, fcc = releases['R1'].get(fv), releases['R1-C'].get(fv)
            row.update(release_follower=fv, hdv_r1_release=releases['R1'].get(h),
                hdv_cruise_release=releases['R1-C'].get(h),
                release_follower_sample_time=follow['time'] if follow else None,
                release_follower_r1=frr, release_follower_cruise=fcc,
                release_follower_delta_s=None if frr is None or fcc is None else frr-fcc)
            row['release_linked_timing_pattern'] = bool(row['gate_linked'] and row['cav_yields_order']
                and row['delayed_cav_advanced_hdv'] and follow is not None
                and follow['time'] >= link['trigger_time'] and frr is not None and fcc is not None
                and frr >= row['hdv_r1_release']-1e-7 and frr-fcc <= -.5+1e-7)
            pairs.append(row)
    return pairs, trigger_rows


def first_paired_divergence(frames, cruise_frames):
    other = {round(f['time'], 7): f for f in cruise_frames}
    command_event, motion_event = None, None
    for f in frames:
        cf = other.get(round(f['time'], 7))
        if cf is None:
            break
        if command_event is None:
            different = [v for v, a in f['commands'].items()
                         if v in cf['commands'] and abs(a-cf['commands'][v]) > 1e-7]
            if different:
                command_event = dict(time=f['control_time'], vehicle=sorted(different)[0])
        if motion_event is None:
            different = [v for v, s in f['vehicles'].items() if v in cf['vehicles'] and
                         (s[0] != cf['vehicles'][v][0] or
                          max(abs(s[k]-cf['vehicles'][v][k]) for k in [1,2,4,5]) > 1e-6)]
            if different:
                motion_event = dict(time=f['time'], vehicle=sorted(different)[0])
        if command_event and motion_event:
            break
    assert command_event and motion_event
    assert motion_event['time'] >= command_event['time']+DT-1e-7
    return dict(first_command_change_time=command_event['time'],
                first_command_change_vehicle=command_event['vehicle'],
                first_motion_change_time=motion_event['time'],
                first_motion_change_vehicle=motion_event['vehicle'])
