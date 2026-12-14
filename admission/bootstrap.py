from collections import defaultdict
import random
import statistics as stats

def paired_estimate(pairs,field):
    valid=[p for p in pairs if p[field] is not None]
    out=dict(total_pairs=len(pairs),available_pairs=len(valid),mean=None,ci95=None,
             wins=sum(p[field]<-1e-8 for p in valid),minimum=min((p[field] for p in valid),default=None),
             maximum=max((p[field] for p in valid),default=None))
    if len(valid)!=len(pairs) or not pairs:return out
    groups=defaultdict(list)
    for p in pairs:groups[p["count"],p["mix"],p["tau"]].append(p[field])
    out["mean"]=stats.mean(stats.mean(v) for v in groups.values())
    rng=random.Random(2701)
    draws=sorted(sum(sum(rng.choices(values,k=len(values)))/len(values) for values in groups.values())/len(groups) for _ in range(10000))
    out["ci95"]=[draws[249],draws[9749]]
    return out
