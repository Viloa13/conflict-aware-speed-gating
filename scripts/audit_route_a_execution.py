"""Quantify actual jerk and HDV braking in frozen admission-system traces."""

import argparse
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path
import shutil

from src.src_ctde.admission_execution_audit import execution_audit, summarize_execution
from src.src_ctde.admission_mechanisms import emergency_events, ssm_context


METHODS=("R0","R1-C","R1","QPA-v2")


def write_json(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,allow_nan=False,indent=2)+"\n",encoding="utf-8")


def write_csv(path,rows):
    if not rows:return
    with path.open("w",newline="",encoding="utf-8-sig") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader()
        for row in rows:
            writer.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v for k,v in row.items()})


def audit_dataset(rows,folder_for,output,cohort,event_cache=None):
    output.mkdir(parents=True,exist_ok=True)
    all_vehicles,all_events,braking,consistency=[],[],[],[]
    samples=defaultdict(list)
    event_cache={} if event_cache is None else event_cache
    for index,row in enumerate(rows):
        folder=folder_for(row)
        with gzip.open(folder/"trajectory.jsonl.gz","rt",encoding="utf-8") as stream:
            frames=[json.loads(line) for line in stream]
        result=execution_audit(frames,row["vehicle_parameters"],row["seed"],row["method"])
        assert result["acceleration_consistency_max_error"]<1e-6
        all_vehicles.extend(result["vehicles"])
        all_events.extend(result["events"])
        for kind,values in result["samples_by_type"].items():samples[row["method"],kind].extend(values)
        consistency.append(dict(seed=row["seed"],method=row["method"],
            acceleration_consistency_max_error=result["acceleration_consistency_max_error"],gap_frames=result["gap_frames"]))
        key=(row["seed"],row["method"])
        if key in event_cache:
            events=event_cache[key]
        else:
            events=emergency_events(frames,row["vehicle_parameters"])
            for event in events:event.update(seed=row["seed"],method=row["method"])
            if events:ssm_context(events,folder/"ssm.xml.gz",frames)
        braking.extend(events)
        if index%20==19:print("EXECUTION_AUDITED",index+1,"/",len(rows),flush=True)
    summary={}
    for method in METHODS:
        summary[method]={}
        for kind in ("cav","hv_normal"):
            vs=[v for v in all_vehicles if v["method"]==method and v["type"]==kind]
            es=[e for e in all_events if e["method"]==method and e["type"]==kind]
            summary[method][kind]=summarize_execution(vs,es,samples[method,kind])
    emergency={}
    for method in METHODS:
        selected=[e for e in braking if e["method"]==method]
        concurrent=[e for e in selected if ((e["ssm"]["crossing"]["min_ttc_s"] is not None and e["ssm"]["crossing"]["min_ttc_s"]<3)
                    or (e["ssm"]["crossing"]["max_drac_mps2"] is not None and e["ssm"]["crossing"]["max_drac_mps2"]>3))]
        associated=[e for e in selected if e["ssm"]["crossing"]["associated_pet_s"] is not None and e["ssm"]["crossing"]["associated_pet_s"]<2]
        emergency[method]=dict(events=len(selected),tasks=len({e["seed"] for e in selected}),
            vehicles=len({(e["seed"],e["vehicle"]) for e in selected}),duration_s=sum(e["duration_s"] for e in selected),
            concurrent_crossing_TTC_DRAC_alert_events=len(concurrent),concurrent_alert_tasks=len({e["seed"] for e in concurrent}),
            associated_PET_below_2_events=len(associated),associated_PET_below_2_tasks=len({e["seed"] for e in associated}))
    document=dict(cohort=cohort,methods=summary,hdv_emergency=emergency,
        valid_history="three consecutive observations at 0.1s; two accelerations reconstructed from continuous speeds",
        jerk_threshold_mps3=10,threshold_tolerance=1e-7,attribution="command-response consistency, not SUMO safety-module identification",
        runs=len(rows),consistency=consistency)
    write_json(output/"summary.json",document)
    write_json(output/"hdv_emergency_events.json",braking)
    write_csv(output/"vehicle_jerk.csv",all_vehicles)
    write_csv(output/"jerk_events.csv",all_events)
    render_report(output,document)
    root=Path(__file__).resolve().parents[1]
    for rel in ("src/src_ctde/admission_execution_audit.py","scripts/audit_route_a_execution.py","tests/test_admission_execution_audit.py"):
        dest=output/"source"/rel;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(root/rel,dest)
    return document


def render_report(output,d):
    def f(v):return "NA" if v is None else f"{v:.3f}"
    lines=["# 实际 jerk 与 HDV 紧急制动的执行层审计","",f'数据集：{d["cohort"]}，{d["runs"]} 条既有回放。',"",
        "jerk 由连续速度序列得到的两个相邻加速度差分计算；同一车辆须有三个连续 0.1 s 观测。首次插入、缺车、记录间断后的不足历史不计算 jerk。以 |j|>10+1e-7 m/s³ 计越界；连续越界区间合为事件。持续时间单位为 vehicle-seconds。","",
        "## CAV 执行表现","","| 方法 | 越界步数 | 连续事件数 | 越界车辆/有效车辆 | 越界时间 | 越界时间占比 | 车辆峰值P50/P95 | 最大jerk |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for method in METHODS:
        s=d["methods"][method]["cav"];p=s["vehicle_peak_distribution"]
        lines.append(f'| {method} | {s["exceed_samples"]} | {s["exceed_events"]} | {s["vehicles_exceeding"]}/{s["vehicles_with_valid_history"]} | {f(s["exceed_vehicle_seconds"])} | {100*s["exceed_time_fraction"]:.2f}% | {f(p["p50"])}/{f(p["p95"])} | {f(p["max"])} |')
    lines += ["","## CAV 越界步的响应归类","",
        "| 方法 | 当前额外限速 | 前步限速后解除 | 零速截断一致 | 无外部指令 | 指令本身越界 | 未解释 |",
        "| --- | --- | --- | --- | --- | --- | --- |"]
    for method in METHODS:
        a=d["methods"][method]["cav"]["attribution_samples"]
        lines.append(f'| {method} | '+" | ".join(str(a[k]) for k in ("additional_restriction_present","additional_restriction_release","zero_speed_floor_consistent","native_control_without_external_command","command_change_over_limit","unresolved"))+" |")
    lines += ["","额外限速表示实际下一步速度低于当前加速度指令在非负速度积分下的预测；该类与 SUMO 原生约束或其解除一致，但不能仅凭归档区分跟驰、路口路权、弯道速度或其他内部安全模块。零速截断单列，不统一归为安全介入。R0 没有外部加速度指令，其运动来自原生控制，不能把原生控制的全部变化称为安全干预。","",
        "## HDV 实际 jerk","","| 方法 | 越界步数 | 连续事件数 | 越界车辆/有效车辆 | 越界时间 | 车辆峰值P50/P95 | 最大jerk |",
        "| --- | --- | --- | --- | --- | --- | --- |"]
    for method in METHODS:
        s=d["methods"][method]["hv_normal"];p=s["vehicle_peak_distribution"]
        lines.append(f'| {method} | {s["exceed_samples"]} | {s["exceed_events"]} | {s["vehicles_exceeding"]}/{s["vehicles_with_valid_history"]} | {f(s["exceed_vehicle_seconds"])} | {f(p["p50"])}/{f(p["p95"])} | {f(p["max"])} |')
    lines += ["","## 全部有效时间步的绝对 jerk 分布","",
        "此表按有效时间步统计，与上面的车辆峰值分布具有不同分母。jerk 单位为 m/s³。","",
        "| 方法 | 车辆类别 | P50 | P90 | P95 | P99 | 最大值 |","| --- | --- | --- | --- | --- | --- | --- |"]
    for method in METHODS:
        for kind in ("cav","hv_normal"):
            dist=d["methods"][method][kind]["abs_jerk_distribution"]
            lines.append(f'| {method} | {kind} | '+" | ".join(f(dist[k]) for k in ("p50","p90","p95","p99","max"))+" |")
    lines += ["","## 紧急制动与交叉告警的时间关系","",
        "同时告警只指紧急制动区间内 TTC<3 s 或 DRAC>3 m/s²；PET<2 s 是相关完整交叉相遇的后验结果，不计作制动时刻的同时告警。SSM 时间平移 +0.1 s 与步后轨迹对齐。","",
        "| 方法 | 紧急制动事件 | 涉及任务 | 涉及HDV | 持续时间 | 同时TTC/DRAC告警事件 | 关联PET<2事件/任务 |",
        "| --- | --- | --- | --- | --- | --- | --- |"]
    for method,e in d["hdv_emergency"].items():
        lines.append(f'| {method} | {e["events"]} | {e["tasks"]} | {e["vehicles"]} | {f(e["duration_s"])} | {e["concurrent_crossing_TTC_DRAC_alert_events"]} | {e["associated_PET_below_2_events"]}/{e["associated_PET_below_2_tasks"]} |')
    lines += ["","## 解释范围","","控制器只保证已定义的指令层 jerk 限制，实际运动不满足同一硬约束。越界步数、连续事件、车辆发生比例和持续时间是不同量；不能将时间步、车辆或交叉相遇当作独立交通任务进行推断。摘要同时提供逐步绝对 jerk 分位数和车辆峰值分布。不同控制器运行时长不同，比较应保留暴露时间占比。","",
        "详细记录见 vehicle_jerk.csv、jerk_events.csv、hdv_emergency_events.json 和 summary.json。"]
    (output/"report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir",type=Path,required=True)
    parser.add_argument("--qpa-dir",type=Path,required=True)
    parser.add_argument("--output-dir",type=Path,required=True)
    args=parser.parse_args();source,qpa,output=args.source_dir.resolve(),args.qpa_dir.resolve(),args.output_dir.resolve()
    base=json.loads((source/"results.json").read_text(encoding="utf-8"))["results"]
    revised=json.loads((qpa/"results.json").read_text(encoding="utf-8"))["results"]
    rows=[r for r in base if r["method"] in ("R0","R1-C","R1")]+revised
    cache=defaultdict(list)
    for e in json.loads((qpa.parent/"emergency_events.json").read_text(encoding="utf-8")):
        cache[e["seed"],e["method"]].append(e)
    for r in rows:
        if r["method"] in ("R1-C","R1"):cache.setdefault((r["seed"],r["method"]),[])
    def folder(row):
        return (qpa if row["method"]=="QPA-v2" else source)/"runs"/str(row["seed"])/row["method"]
    d=audit_dataset(rows,folder,output,"A2 exploratory tasks 91000–91039 with revised QPA-v2",cache)
    print(json.dumps({m:d["methods"][m]["cav"] for m in METHODS},ensure_ascii=False),flush=True)


if __name__=="__main__":main()
