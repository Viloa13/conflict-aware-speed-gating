"""Reproduce frozen task plans, analyses and manuscript assets."""

import argparse
from contextlib import redirect_stdout
import json
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parent


def tasks(output):
    from admission.intersection_admission_study import RoadModel, generate_task, write_routes
    road = RoadModel.read(ROOT/'assets/l2a.net.xml')
    plans = json.loads((ROOT/'data/task_plans.json').read_text(encoding='utf-8'))
    directory = output/'tasks'
    directory.mkdir(parents=True,exist_ok=True)
    for seed, expected in plans.items():
        actual = generate_task(road,int(seed),expected['count'],expected['mix'],expected['tau'])
        assert actual == expected, seed
        (directory/(seed+'.json')).write_text(json.dumps(actual,indent=2)+'\n',encoding='utf-8')
        write_routes(actual,directory/(seed+'.rou.xml'),ROOT/'assets/vehicle_types.rou.xml')
    print('Reconstructed 80 matching task plans and route files:',directory)


def statistics(output):
    from admission.statistics_report import analyze
    from admission.bootstrap import paired_estimate
    output.mkdir(parents=True,exist_ok=True)
    with (output/'statistics.log').open('w',encoding='utf-8') as stream, redirect_stdout(stream):
        analyze(output)
    data = json.loads((ROOT/'data/paper_data.json').read_text(encoding='utf-8'))
    estimates = []
    for group in data['groups']+data['overall']:
        selected = [p for p in data['pairs'] if p['cohort']==group['cohort']
                    and p['reference']==group.get('reference','R1-C')
                    and ('count' not in group or (p['count'],p['mix'])==(group['count'],group['mix']))]
        for field, expected in group.items():
            if not isinstance(expected,dict) or 'ci95' not in expected:
                continue
            actual = paired_estimate(selected,field)
            if field=='gain_pct':
                actual['wins']=sum(p[field]>1e-8 for p in selected)
            assert abs(actual['mean']-expected['mean']) < 1e-8
            assert max(abs(a-b) for a,b in zip(actual['ci95'],expected['ci95'])) < 1e-8
            assert actual['wins']==expected['wins']
            estimates.append(dict(cohort=group['cohort'],count=group.get('count'),mix=group.get('mix'),
                reference=group.get('reference','R1-C'),field=field,**actual))
    (output/'paired_estimates.json').write_text(json.dumps(estimates,indent=2)+'\n',encoding='utf-8')
    expected = json.loads((ROOT/'data/statistical_summary.json').read_text(encoding='utf-8'))
    actual = json.loads((output/'statistical_summary.json').read_text(encoding='utf-8'))
    assert actual == expected
    print('Reproduced secondary statistics and',len(estimates),'paired bootstrap estimates:',output)


def assets(output):
    from admission import paper_assets
    for name in ['figures','tables']:
        (output/name).mkdir(parents=True,exist_ok=True)
    paper_assets.HERE = output
    data = json.loads((ROOT/'data/paper_data.json').read_text(encoding='utf-8'))
    paper_assets.tables(data)
    paper_assets.figures(data)
    paper_assets.passage_figure()
    paper_assets.execution_table()
    print('Recreated manuscript tables and three figures:',output)


def run(output,seed,method):
    from admission.replay import run_episode, sumo_tools
    from admission.intersection_admission_study import write_routes
    executable,_,_ = sumo_tools()
    version = subprocess.run([str(executable),'--version'],capture_output=True,text=True,check=True).stdout.splitlines()[0]
    if version.split()[-1] != '1.27.1':
        raise RuntimeError('The frozen simulation uses SUMO 1.27.1; installed version: '+version)
    plans = json.loads((ROOT/'data/task_plans.json').read_text(encoding='utf-8'))
    task = plans[str(seed)]
    (output/'tasks').mkdir(parents=True,exist_ok=True)
    write_routes(task,output/'tasks'/f'{seed}.rou.xml',ROOT/'assets/vehicle_types.rou.xml')
    result = run_episode(output,task,method,instrument=True)
    print(json.dumps({k:result[k] for k in ['seed','method','complete','team_s','cav_s','hdv_s']},indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['tasks','statistics','assets','run'])
    parser.add_argument('--output',type=Path,default=ROOT/'reproduced')
    parser.add_argument('--seed',type=int,choices=list(range(91000,91040))+list(range(92000,92040)),default=92020)
    parser.add_argument('--method',choices=['R0','R1-C','R1','QPA-v2'],default='R1')
    args=parser.parse_args()
    if args.command=='run': run(args.output,args.seed,args.method)
    else: {'tasks':tasks,'statistics':statistics,'assets':assets}[args.command](args.output)
