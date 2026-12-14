"""Secondary task-level statistics from archived plans and costs."""
import csv
import json
from pathlib import Path
import statistics as stats
import numpy as np
from .admission_statistical_audit import demand_audit, leave_one_out, planned_exposure, exposure_audit
from .intersection_admission_study import RoadModel
from .io import write_csv, write_json
PAPER=Path(__file__).resolve().parents[1]
OUTPUT=PAPER/'reproduced'
def analyze(output=OUTPUT):
    output.mkdir(parents=True,exist_ok=True)
    plans=json.loads((PAPER/'data/task_plans.json').read_text(encoding='utf-8'))
    with (PAPER/'data/gate_paired_tasks.csv').open(encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        row['cohort'] = row['cohort'].lower()
    assert len(rows) == 80 and {r['reference'] for r in rows} == {'R1-C'}
    demand, exposure = [], []
    result = dict(bootstrap_draws=10000, bootstrap_seed=2701, analysis_status='secondary/exploratory')
    for cohort in ['discovery','confirmation']:
        cohort_rows = [r for r in rows if r['cohort'] == cohort]
        assert len(cohort_rows) == 40
        road = RoadModel.read(PAPER/'data/intersection.net.xml')
        for r in cohort_rows:
            r['count'],r['tau'],r['seed'] = int(r['count']),float(r['tau']),int(r['seed'])
            r['delta_team_s'] = float(r['delta_team_s'])
            task = plans[str(r['seed'])]
            proxy = planned_exposure(task, road)
            r.update(proxy)
            exposure.append(dict(cohort=cohort,seed=r['seed'],count=r['count'],mix=r['mix'],tau=r['tau'],
                **proxy,delta_per_vehicle_s=r['delta_team_s']/r['count']))
        dd = demand_audit(cohort_rows)
        demand.extend(dict(cohort=cohort,**r) for r in dd)
        result[cohort] = dict(demand=dd, exposure=exposure_audit(cohort_rows))
    primary = [r for r in rows if r['cohort']=='confirmation' and r['count']==44 and r['mix']=='straight']
    assert len(primary)==10
    loo = leave_one_out(primary)
    values = [r['delta_team_s'] for r in primary]
    result['confirmation_primary'] = dict(tasks=10,mean=stats.mean(values),median=stats.median(values),
        q1=float(np.quantile(values,.25)),q3=float(np.quantile(values,.75)),
        minimum=min(values),maximum=max(values),wins=sum(v < -1e-8 for v in values),
        loo_balanced_mean_range=[min(r['mean_vehicle_seconds'] for r in loo),max(r['mean_vehicle_seconds'] for r in loo)],
        loo_task_mean_range=[min(r['ordinary_task_mean_vehicle_seconds'] for r in loo),max(r['ordinary_task_mean_vehicle_seconds'] for r in loo)],
        loo_all_negative=all(r['mean_vehicle_seconds']<0 for r in loo))
    write_csv(output/'demand_contrasts.csv', demand)
    write_csv(output/'leave_one_task_out.csv', loo)
    write_csv(output/'planned_conflict_exposure.csv', exposure)
    write_json(output/'statistical_summary.json', result)
    return result
