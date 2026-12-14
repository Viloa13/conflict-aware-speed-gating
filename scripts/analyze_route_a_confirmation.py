"""Evaluate preregistered route-A confirmation endpoints and execution costs."""

import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
import random
import shutil
import statistics as stats

from scripts.audit_route_a_execution import audit_dataset,write_csv,write_json
from src.src_ctde.admission_mechanisms import TIME_PARTS,audit_frames,emergency_events,ssm_context
from src.src_ctde.intersection_admission_study import RoadModel,qpa_execution_audit


METHODS=("R0","R1-C","R1","QPA-v2")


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


def method_summary(rows,execution):
    out={}
    for method in METHODS:
        rs=[r for r in rows if r["method"]==method]
        good=[r for r in rs if r["complete"]]
        all_complete=len(rs)==len(good)
        out[method]=dict(tasks=len(rs),completed=len(good),
            collision_tasks=sum(bool(r["collision_records"]) or r["collision_xml_records"]>0 for r in rs),
            teleport_tasks=sum(bool(r["teleports"]) for r in rs),timeout_tasks=sum(r["timeout"] for r in rs),
            team_s=stats.mean(r["team_s"] for r in rs) if all_complete else None,
            cav_s=stats.mean(r["cav_s"] for r in rs) if all_complete else None,
            hdv_s=stats.mean(r["hdv_s"] for r in rs) if all_complete else None,
            conditional_complete_team_s=stats.mean(r["team_s"] for r in good) if good else None,
            censored_vehicle_seconds=stats.mean(r["censored_vehicle_seconds"] for r in rs),
            mean_crossing_alerts=stats.mean(r["ssm"]["crossing"]["alerts"] for r in rs),
            hdv_brake_seconds=stats.mean(sum(r["hdv_brake_time_s"].values()) for r in rs),
            jerk=execution["methods"][method],emergency=execution["hdv_emergency"][method])
    return out


def analyze(output):
    document=json.loads((output/"results.json").read_text(encoding="utf-8"));rows=document["results"]
    assert len(rows)==160 and {r["seed"] for r in rows}==set(range(92000,92040))
    road=RoadModel.read(output/"source/assets/scenarios/l3/l2a.net.xml")
    vehicles,events,components,event_cache=[],[],{},{}
    gates={};unavailable=[];qpa_audits=[]
    for index,row in enumerate(rows):
        folder=output/"runs"/str(row["seed"])/row["method"]
        with gzip.open(folder/"trajectory.jsonl.gz","rt",encoding="utf-8") as stream:frames=[json.loads(line) for line in stream]
        task=json.loads((output/"tasks"/f'{row["seed"]}.json').read_text(encoding="utf-8"))
        key=row["seed"],row["method"]
        if row["complete"] and not row["teleports"]:
            vs,es,gate=audit_frames(task,row,frames,road)
            vehicles.extend(vs);components[key]=vs;gates[key]=gate
        else:
            es=emergency_events(frames,row["vehicle_parameters"])
            for e in es:e.update(seed=row["seed"],method=row["method"])
            components[key]=None
            unavailable.append(dict(seed=row["seed"],method=row["method"],reason="incomplete_or_teleport"))
        if es:ssm_context(es,folder/"ssm.xml.gz",frames)
        events.extend(es);event_cache[key]=es
        if row["method"]=="QPA-v2":qpa_audits.append(dict(seed=row["seed"],**qpa_execution_audit(row),infeasible_arming=len(row["qpa_infeasible_arming"])))
        if index%20==19:print("CONFIRMATION_COMPONENTS",index+1,"/160",flush=True)
    write_csv(output/"vehicle_time_components.csv",vehicles)
    write_json(output/"hdv_emergency_events.json",events)
    execution=audit_dataset(rows,lambda r:output/"runs"/str(r["seed"])/r["method"],output/"execution_audit",
                            "A2.3 independent tasks 92000–92039",event_cache)
    lookup={(r["seed"],r["method"]):r for r in rows}
    pairs=[]
    for seed in range(92000,92040):
        one=lookup[seed,"R1"]
        for reference in ("R1-C","R0","QPA-v2"):
            other=lookup[seed,reference]
            complete=one["complete"] and other["complete"]
            p=dict(seed=seed,count=one["count"],mix=one["mix"],tau=one["tau"],reference=reference,
                delta_team_s=one["team_s"]-other["team_s"] if complete else None,
                delta_cav_s=one["cav_s"]-other["cav_s"] if complete else None,
                delta_hdv_s=one["hdv_s"]-other["hdv_s"] if complete else None)
            a,b=components[seed,"R1"],components[seed,reference]
            for group,kind in (("all",None),("cav","cav"),("hdv","hv_normal")):
                for part in TIME_PARTS:
                    p[f"delta_{group}_{part}"]=(sum(v[part] for v in a if kind is None or v["type"]==kind)
                        -sum(v[part] for v in b if kind is None or v["type"]==kind)) if a is not None and b is not None else None
                values=[p[f"delta_{group}_{part}"] for part in ("upstream_queue_s","entrance_queue_s")]
                p[f"delta_queue_{group}_s"]=sum(values) if all(v is not None for v in values) else None
            p["delta_hdv_clear_s"]=(sum(one["entry_exit"][v]["clear"]-other["entry_exit"][v]["clear"]
                for v,z in one["vehicle_parameters"].items() if z["type"]=="hv_normal") if complete else None)
            pairs.append(p)
    write_csv(output/"paired_differences.csv",pairs)
    overall={reference:{field:paired_estimate([p for p in pairs if p["reference"]==reference],field)
        for field in ("delta_team_s","delta_cav_s","delta_hdv_s","delta_queue_all_s","delta_queue_cav_s","delta_queue_hdv_s")}
        for reference in ("R1-C","R0","QPA-v2")}
    cells=[];groups=[]
    for count in (22,44):
        for mix in ("straight","turning"):
            gp=[p for p in pairs if p["reference"]=="R1-C" and p["count"]==count and p["mix"]==mix]
            group=dict(count=count,mix=mix,**{field:paired_estimate(gp,field) for field in
                ("delta_team_s","delta_cav_s","delta_hdv_s","delta_queue_all_s","delta_queue_cav_s","delta_queue_hdv_s","delta_hdv_clear_s")})
            group["components"]={part:paired_estimate(gp,"delta_all_"+part)["mean"] for part in TIME_PARTS}
            groups.append(group)
            for tau in (1.0,1.3):
                cp=[p for p in gp if p["tau"]==tau]
                cells.append(dict(count=count,mix=mix,tau=tau,**{field:paired_estimate(cp,field) for field in
                    ("delta_team_s","delta_cav_s","delta_hdv_s","delta_queue_all_s")}))
    primary=next(g for g in groups if g["count"]==44 and g["mix"]=="straight")
    secondary=next(g for g in groups if g["count"]==22 and g["mix"]=="turning")
    primary_replicated=(primary["delta_team_s"]["mean"] is not None and primary["delta_queue_all_s"]["mean"] is not None
                        and primary["delta_team_s"]["mean"]<0 and primary["delta_queue_all_s"]["mean"]<0)
    secondary_replicated=(secondary["delta_team_s"]["mean"] is not None and secondary["delta_queue_cav_s"]["mean"] is not None
        and secondary["delta_queue_hdv_s"]["mean"] is not None and secondary["delta_team_s"]["mean"]>=0
        and secondary["delta_queue_cav_s"]["mean"]>0 and secondary["delta_queue_hdv_s"]["mean"]<0)
    bad=sum(not r["complete"] or bool(r["teleports"]) or bool(r["collision_records"]) or r["collision_xml_records"]>0 for r in rows)
    ungranted=sum(len(r["ungranted_entries"]) for r in qpa_audits)
    if bad or ungranted:decision="control_validity_issue_no_efficiency_superiority_claim"
    elif primary_replicated:decision="primary_direction_replicated_restricted_empirical_manuscript"
    else:decision="primary_not_replicated_pause_submission_preparation"
    summary=dict(methods=method_summary(rows,execution),overall=overall,cells=cells,groups=groups,
        primary=primary,secondary=secondary,primary_direction_replicated=primary_replicated,
        secondary_full_pattern_replicated=secondary_replicated,control_validity_issue_runs=bad,
        qpa_v2_ungranted_entries=ungranted,qpa_v2_audits=qpa_audits,decision=decision,
        time_decomposition_unavailable=unavailable,
        maximum_time_reconstruction_error_s=max((abs(v["reconstruction_error_s"]) for v in vehicles),default=None),
        exploratory_execution_audit="existing_execution_audit/summary.json",confirmation_execution_audit="execution_audit/summary.json")
    old=json.loads((Path(document["protocol"]["revised_controller_data"])/"mechanism_analysis.json").read_text(encoding="utf-8"))
    summary["exploratory_groups"]=old["groups"]
    write_json(output/"analysis.json",summary)
    render_report(output,summary)
    root=Path(__file__).resolve().parents[1]
    for rel in ("scripts/analyze_route_a_confirmation.py","scripts/audit_route_a_execution.py",
                "src/src_ctde/admission_execution_audit.py","src/src_ctde/admission_mechanisms.py",
                "tests/test_route_a_confirmation.py","tests/test_route_a_confirmation_analysis.py","tests/test_admission_execution_audit.py"):
        target=output/"source"/rel;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(root/rel,target)
    print("DECISION",decision,"PRIMARY",primary["delta_team_s"],"SECONDARY",secondary_replicated,flush=True)


def render_report(output,s):
    def f(v):return "NA" if v is None else f"{v:.3f}"
    def ci(e):return "NA" if e["ci95"] is None else f'[{e["ci95"][0]:.3f}, {e["ci95"][1]:.3f}]'
    p=s["primary"];q=s["secondary"]
    decision_text={"primary_direction_replicated_restricted_empirical_manuscript":"主要方向在独立样本中重复出现，可以进入限定主张的实证论文写作。",
                   "primary_not_replicated_pause_submission_preparation":"主要方向未在独立样本中重复出现，暂停投稿准备。",
                   "control_validity_issue_no_efficiency_superiority_claim":"存在控制有效性问题，不作效率优越性主张。"}[s["decision"]]
    lines=["# A2.3：独立任务确认","",
        "When Does Conflict-Zone Admission Control Help? Queueing Effects and Human-Driver Externalities at Mixed-Traffic Intersections","",
        f'44车直行组的团队差为 {f(p["delta_team_s"]["mean"])}，入口及上游排队差为 {f(p["delta_queue_all_s"]["mean"])} vehicle-seconds。主要方向检验'+("得到支持。" if s["primary_direction_replicated"] else "未得到支持。")+" "+decision_text,"",
        "新任务种子 92000–92039；八配置各五次重复，四个冻结控制器共 160 条回放。R1−R1-C 识别共享低层下额外门控作用；R1−QPA-v2 比较两套完整控制系统，不单独归因于优先权规则。","",
        "## 预先指定的确认结果","",
        "次要检验的三项方向"+("同时重复出现。" if s["secondary_full_pattern_replicated"] else "未同时重复出现；不能将其完整负担转移解释保留为已确认结论。")+"方向判断与区间精度分开报告。","",
        "| 预指定组 | Δ团队 R1−巡航 | 95%区间 | Δ入口/上游排队 | 95%区间 | ΔCAV排队 | ΔHDV排队 | 胜出 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for label,g in (("主要：44车直行",s["primary"]),("次要：22车转向",s["secondary"])):
        a,q=g["delta_team_s"],g["delta_queue_all_s"]
        lines.append(f'| {label} | {f(a["mean"])} | {ci(a)} | {f(q["mean"])} | {ci(q)} | {f(g["delta_queue_cav_s"]["mean"])} | {f(g["delta_queue_hdv_s"]["mean"])} | {a["wins"]}/{a["available_pairs"]} |')
    old_primary=next(g for g in s["exploratory_groups"] if g["count"]==44 and g["mix"]=="straight")
    old_secondary=next(g for g in s["exploratory_groups"] if g["count"]==22 and g["mix"]=="turning")
    lines += ["","探索性样本与独立确认样本分开呈现，不合并为确认检验样本：","",
        "| 预指定量 | 探索性均值 | 独立样本均值 | 独立样本95%区间 |","| --- | --- | --- | --- |"]
    values=[("44车直行：团队差",old_primary["mean_delta_team_s"],s["primary"]["delta_team_s"]),
        ("44车直行：入口/上游排队差",sum(old_primary["components"]["all"][k] for k in ("upstream_queue_s","entrance_queue_s")),s["primary"]["delta_queue_all_s"]),
        ("22车转向：团队差",old_secondary["mean_delta_team_s"],s["secondary"]["delta_team_s"]),
        ("22车转向：CAV排队差",sum(old_secondary["components"]["cav"][k] for k in ("upstream_queue_s","entrance_queue_s")),s["secondary"]["delta_queue_cav_s"]),
        ("22车转向：HDV排队差",sum(old_secondary["components"]["hdv"][k] for k in ("upstream_queue_s","entrance_queue_s")),s["secondary"]["delta_queue_hdv_s"])]
    for label,old_value,new in values:lines.append(f'| {label} | {f(old_value)} | {f(new["mean"])} | {ci(new)} |')
    lines += ["","## 八配置报告","","负值表示 R1 成本更低。单位为每任务车辆累计时间，vehicle-seconds。","",
        "| 车辆数 | 路线 | tau | Δ团队 | ΔCAV | ΔHDV | Δ入口/上游排队 | 胜出 |","| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for g in s["cells"]:
        e=g["delta_team_s"]
        lines.append(f'| {g["count"]} | {g["mix"]} | {g["tau"]} | {f(e["mean"])} | {f(g["delta_cav_s"]["mean"])} | {f(g["delta_hdv_s"]["mean"])} | {f(g["delta_queue_all_s"]["mean"])} | {e["wins"]}/{e["available_pairs"]} |')
    lines += ["","## 完整控制系统比较","","| 方法 | 完成 | 团队时间 | CAV时间 | HDV时间 | 碰撞 | teleport | 超时 |","| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for method,m in s["methods"].items():
        lines.append(f'| {method} | {m["completed"]}/{m["tasks"]} | {f(m["team_s"])} | {f(m["cav_s"])} | {f(m["hdv_s"])} | {m["collision_tasks"]} | {m["teleport_tasks"]} | {m["timeout_tasks"]} |')
    lines += ["",f'QPA-v2 未授权进入数为 {s["qpa_v2_ungranted_entries"]}。完整成本有缺失时不计算无条件效率估计，不用成功子集替代总体排名。',""]
    for ref in ("R1-C","R0","QPA-v2"):
        g=s["overall"][ref];e=g["delta_team_s"]
        lines.append(f'- R1−{ref}：团队 {f(e["mean"])}，95%区间 {ci(e)}，胜出 {e["wins"]}/{e["available_pairs"]}；CAV {f(g["delta_cav_s"]["mean"])}，HDV {f(g["delta_hdv_s"]["mean"])}。')
    lines += ["","## 不重叠时间分解","","| 条件 | Δ团队 | 插入 | 上游排队 | 入口排队 | 入口行驶 | 区内低速 | 区内行驶 | 出口低速 | 出口行驶 | ΔHDV清空时刻合计 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for g in s["groups"]:
        lines.append(f'| {g["count"]}/{g["mix"]} | {f(g["delta_team_s"]["mean"])} | '+" | ".join(f(g["components"][p]) for p in TIME_PARTS)+f' | {f(g["delta_hdv_clear_s"]["mean"])} |')
    lines += ["",f'逐车时间重建最大误差 {s["maximum_time_reconstruction_error_s"]} s。时间分量为描述性路径分解，不代表各分量的独立因果效应。',"",
        "## 实际 jerk 与 HDV 制动","","CAV jerk 只在三点连续的有效车辆历史上计算。持续时间为 vehicle-seconds；分布及 HDV jerk 见 execution_audit/report.md。","",
        "| 方法 | jerk越界步数 | 连续事件数 | 越界CAV/有效CAV | 越界持续时间 | 越界时间占比 | 车辆峰值P50/P95 | 最大jerk |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for method,m in s["methods"].items():
        j=m["jerk"]["cav"];p=j["vehicle_peak_distribution"]
        lines.append(f'| {method} | {j["exceed_samples"]} | {j["exceed_events"]} | {j["vehicles_exceeding"]}/{j["vehicles_with_valid_history"]} | {f(j["exceed_vehicle_seconds"])} | {100*j["exceed_time_fraction"]:.2f}% | {f(p["p50"])}/{f(p["p95"])} | {f(p["max"])} |')
    lines += ["","| 方法 | 紧急制动任务 | HDV数 | 事件数 | 持续时间 | 同时交叉TTC/DRAC告警事件 | 关联PET<2事件/任务 |",
        "| --- | --- | --- | --- | --- | --- | --- |"]
    for method,m in s["methods"].items():
        e=m["emergency"]
        lines.append(f'| {method} | {e["tasks"]} | {e["vehicles"]} | {e["events"]} | {f(e["duration_s"])} | {e["concurrent_crossing_TTC_DRAC_alert_events"]} | {e["associated_PET_below_2_events"]}/{e["associated_PET_below_2_tasks"]} |')
    lines += ["","实际 jerk 越界与原生额外速度限制或解除的运动学一致性，不等于识别了 SUMO 内部安全函数。零速截断单列。控制器只具有指令层 jerk 限制，不能宣称车辆实际运动满足同一硬约束。","",
        "紧急制动时的同时交叉告警定义为区间内 TTC<3 s 或 DRAC>3 m/s²。PET 属于相关完整相遇的后验结果，不能将关联 PET<2 s 的次数称为同时危险冲突数。任务、车辆、事件及相遇不作为同一种独立样本混用。","",
        "## 决策与局限","",decision_text,"",
        "本批数据支持高需求直行配置下平均队列收益的可重复性，但不支持每个任务均改善。44车转向组也出现平均收益，不能将有效条件限定为直行组，或单凭该矩阵确定需求与路线因素各自的作用。低需求转向组的 CAV 排队增加得到支持；HDV 排队收益方向未复现，团队时间区间也跨零，因此该组不能写成已经确认的效率负担转移规律。","",
        "独立样本中 R1 的 HDV 紧急制动总事件数和持续时间低于巡航对照，未复现探索性样本中该负担增加的方向；相关低PET相遇仍需单独报告。不能把整体交叉告警变化、紧急制动任务比例或单个风险指标作为统一安全结论。","",
        "主要和次要子组来自探索性结果，当前独立样本承担对其确认作用。任何未复现模式均原样保留，不调整参数、改换主检验组或追加配置。区间跨零不表示控制器等效；每格五次重复的估计仍可能不精确。","",
        "零碰撞不证明安全改善，实际 jerk 和 HDV 制动是控制代价。R1 与 QPA-v2 的差异不能单独归因于调度优先权。原历史 60 条安全补录未执行；本轮结束后停止扩展配置。","",
        "数据：protocol.json、results.json、paired_differences.csv、vehicle_time_components.csv、hdv_emergency_events.json、execution_audit/ 和 runs/。"]
    (output/"report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--output-dir",type=Path,required=True)
    args=parser.parse_args();analyze(args.output_dir.resolve())


if __name__=="__main__":main()
