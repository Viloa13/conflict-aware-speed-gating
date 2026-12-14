"""Secondary task-level statistics for the frozen speed-gate experiment."""

from collections import defaultdict
from itertools import combinations
import random
import statistics as stats

import numpy as np


def cells(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[int(r['count']), r['mix'], float(r['tau'])].append(r)
    return dict(sorted(groups.items()))


def demand_point(rows):
    grouped = cells(rows)
    means = {k: stats.mean(float(r['delta_team_s'])/int(r['count']) for r in rs) for k,rs in grouped.items()}
    low = stats.mean(v for k,v in means.items() if k[0] == 22)
    high = stats.mean(v for k,v in means.items() if k[0] == 44)
    return dict(low=low, high=high, contrast=high-low)


def percentile_interval(values):
    ordered = np.sort(values)
    return [float(ordered[249]), float(ordered[9749])]


def demand_audit(rows):
    grouped = cells(rows)
    keys = list(grouped)
    rng = random.Random(2701)
    draws = np.array([[stats.mean(rng.choices([float(r['delta_team_s'])/int(r['count']) for r in rs], k=len(rs)))
                       for rs in grouped.values()] for _ in range(10000)])
    out = []
    strata = [(m,t) for n,m,t in keys if n == 22]
    for label, strata_used in [('all',strata), *[(f'{m}/{t}',[(m,t)]) for m,t in strata]]:
        low_indices = [keys.index((22,m,t)) for m,t in strata_used]
        high_indices = [keys.index((44,m,t)) for m,t in strata_used]
        low, high = draws[:,low_indices].mean(axis=1), draws[:,high_indices].mean(axis=1)
        chosen = [r for r in rows if (r['mix'],float(r['tau'])) in strata_used]
        point = demand_point(chosen)
        out.append(dict(stratum=label, **point, low_ci95=percentile_interval(low),
                        high_ci95=percentile_interval(high), contrast_ci95=percentile_interval(high-low),
                        low_tasks=sum(int(r['count'])==22 for r in chosen),
                        high_tasks=sum(int(r['count'])==44 for r in chosen)))
    return out


def leave_one_out(rows):
    out = []
    for removed in rows:
        retained = [r for r in rows if r['seed'] != removed['seed']]
        grouped = cells(retained)
        mean = stats.mean(stats.mean(float(r['delta_team_s']) for r in rs) for rs in grouped.values())
        ordinary = stats.mean(float(r['delta_team_s']) for r in retained)
        out.append(dict(removed_seed=int(removed['seed']), removed_delta_s=float(removed['delta_team_s']),
            retained_tasks=len(retained), mean_vehicle_seconds=mean,
            mean_seconds_per_vehicle=mean/44, ordinary_task_mean_vehicle_seconds=ordinary))
    return out


def planned_exposure(task, road):
    vehicles = task['vehicles']
    proxies = {v['id']: (float(v['depart'])+road.lengths[v['lane']]/road.limits[v['lane']],
                         road.turns[v['lane'],v['exit']]) for v in vehicles}
    count = sum(mv in road.foes[mu] and abs(tu-tv) <= 1.5+1e-8
                for (tu,mu),(tv,mv) in combinations(proxies.values(),2))
    return dict(conflict_pairs=count, exposure=2*count/len(vehicles))


def correlation(x, y):
    dx, dy = np.asarray(x)-np.mean(x), np.asarray(y)-np.mean(y)
    norm = np.sqrt(np.dot(dx,dx)*np.dot(dy,dy))
    return float(np.dot(dx,dy)/norm) if norm > 1e-15 else None


def ranks(values):
    array = np.asarray(values)
    return np.array([(np.count_nonzero(array<v)+.5*(np.count_nonzero(array==v)+1)) for v in array])


def exposure_audit(rows):
    groups = cells(rows)
    x = np.array([[r['exposure'] for r in rs] for rs in groups.values()])
    y = np.array([[float(r['delta_team_s'])/int(r['count']) for r in rs] for rs in groups.values()])
    raw = correlation(ranks(x.ravel()), ranks(y.ravel()))
    centered = correlation((x-x.mean(axis=1,keepdims=True)).ravel(),
                           (y-y.mean(axis=1,keepdims=True)).ravel())
    rng = random.Random(2701)
    raw_draws, centered_draws = [], []
    for _ in range(10000):
        indices = np.array([rng.choices(range(x.shape[1]),k=x.shape[1]) for _ in range(len(x))])
        xx, yy = np.take_along_axis(x,indices,axis=1), np.take_along_axis(y,indices,axis=1)
        a = correlation(ranks(xx.ravel()), ranks(yy.ravel()))
        b = correlation((xx-xx.mean(axis=1,keepdims=True)).ravel(), (yy-yy.mean(axis=1,keepdims=True)).ravel())
        if a is not None: raw_draws.append(a)
        if b is not None: centered_draws.append(b)
    assert len(raw_draws) == 10000 and len(centered_draws) == 10000
    return dict(tasks=len(rows), spearman=raw, spearman_ci95=percentile_interval(raw_draws),
        within_configuration_pearson=centered, within_configuration_ci95=percentile_interval(centered_draws),
        exposure_min=float(x.min()), exposure_max=float(x.max()))
