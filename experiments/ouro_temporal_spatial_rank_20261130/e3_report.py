"""Compare E3 frozen predictions with the completed held-out measurements."""
import csv
from pathlib import Path
from statistics import mean

import numpy as np

from e1_atlas import TASKS, atomic, json_read


COMPARATORS=("best_single","equal_positive","dev_positive","direct_signed","cached_echo",
             "reread_feedback","remove_key_pulse","flip_key_pulse","swap_time_order")


def mean_dose(rows):
    return mean(r["dose"] for task in TASKS for r in rows[task])


def paired_utility(first,second,rng):
    arrays=[]
    repairs={}
    for task in TASKS[:-1]:
        a,b=first[task],second[task]
        if [(x["id"],x["gold"]) for x in a]!=[(x["id"],x["gold"]) for x in b]:
            raise ValueError("E3 paired utility requires the same complete held-out questions")
        gains=np.asarray([x["loss"]-y["loss"] for x,y in zip(a,b,strict=True)])
        arrays.append(gains[rng.integers(0,len(gains),(10000,len(gains)))].mean(1))
        ac,bc=([r["gold"]==r["pred"] for r in points] for points in (a,b))
        repairs[task]={"rescued":sum(not x and y for x,y in zip(ac,bc,strict=True)),
                       "damaged":sum(x and not y for x,y in zip(ac,bc,strict=True))}
    return np.quantile(np.mean(arrays,axis=0),[.025,.975]).tolist(),repairs


def compare(arms,ref,other,plan,rng):
    a,b=arms[other],arms[ref]
    obs=b["gain"]-a["gain"]
    p,q=(plan["arms"][k] for k in (ref,other))
    expected=p["predicted_gain"]-q["predicted_gain"] if None not in (p["predicted_gain"],q["predicted_gain"]) else None
    ci,repair=paired_utility(a["rows"],b["rows"],rng)
    dose_gap=mean_dose(b["rows"])-mean_dose(a["rows"])
    return {"contrast":f"{ref}_minus_{other}","predicted_utility_delta":expected,"measured_utility_delta":obs,
            "paired_utility_ci95":ci,"rescues_and_damage":repair,
            "wiki_kl_delta":b["fidelity"]["kl"]-a["fidelity"]["kl"],
            "wiki_nll_delta":b["fidelity"]["delta_nll"]-a["fidelity"]["delta_nll"],"heldout_dose_gap":dose_gap,
            "matched_on_dev":p["development_dose_match_within_2pct"] and q["development_dose_match_within_2pct"],
            "heldout_dose_gap_within_2pct_of_dev_target":abs(dose_gap)<=.02*plan["common_development_dose"],
            "predicted_sign_matches":None if expected is None or expected==0. or obs==0. else expected*obs>0.}


def build(output,freeze):
    rng=np.random.default_rng(42)
    out=Path(output)
    cells=[]
    table=[]
    for k,plans in freeze["depths"].items():
        for plan in plans:
            q=plan["q"]
            report=json_read(out/f"e3_k{k}_q{q}.json")
            arms=report["arms"]
            if report["lock"]!=plan or set(arms)!=set(plan["arms"]) or not set(COMPARATORS)<=set(arms):
                raise ValueError("The E3 held-out arm roster no longer matches the frozen design")
            predicted=[]
            for name,arm in arms.items():
                for task in TASKS:
                    if [r["id"] for r in arm["rows"][task]]!=freeze["confirmation_ids"][task]:
                        raise ValueError(f"Incomplete E3 held-out cohort {name}/{task}")
                record={"K":int(k),"q":q,"arm":name,"predicted_gain":plan["arms"][name]["predicted_gain"],
                        "predicted_local_kl":plan["arms"][name]["predicted_local_kl"],"measured_gain":arm["gain"],
                        "measured_wiki_kl":arm["fidelity"]["kl"],"measured_wiki_delta_nll":arm["fidelity"]["delta_nll"],
                        "measured_mean_dose":mean_dose(arm["rows"])}
                predicted.append(record)
                table.append(record)
            pairs=[compare(arms,"fisher_signed",key,plan,rng) for key in COMPARATORS]
            cells.append({"K":int(k),"q":q,"arms":predicted,"fisher_signed_contrasts":pairs})
    atomic(out/"E3_CONFIRMATION_SUMMARY.json",{"status":"E3_MEASURED_PREDICTIONS_AND_CONTROLS_COMPLETE","cells":cells})
    path=out/"E3_PREDICTIONS_VS_MEASURED.csv"
    tmp=path.with_suffix(".partial")
    with tmp.open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    tmp.replace(path)
    txt=["# E3 任务与保真的时序组合", "",
         "固定旧 Rank-1 读写向量。在开发数据写出受 Fisher 约束的有符号组合、正系数组合与单站点对照。"
         "下表给出留出任务上 Fisher 有符号方案相对最强单站点与最强开发正方案的配对比较。"
         "正的任务效用差代表更低的平均候选损失。KL 和 ΔNLL 单独测量。", "",
         "| K | q | 对照 | 任务效用差 | 配对 95% 区间 | Wiki KL 差 | Wiki ΔNLL 差 | 留出剂量差 |",
         "| ---: | ---: | --- | ---: | --- | ---: | ---: | ---: |"]
    for c in cells:
        for p in c["fisher_signed_contrasts"]:
            if p["contrast"] not in ("fisher_signed_minus_best_single","fisher_signed_minus_dev_positive"):
                continue
            label={"fisher_signed_minus_best_single":"最强单站点","fisher_signed_minus_dev_positive":"开发最优正系数"}[p["contrast"]]
            l,h=p["paired_utility_ci95"]
            txt.append(f"| {c['K']} | {c['q']} | {label} | {p['measured_utility_delta']:.4f} | [{l:.4f}, {h:.4f}] | "
                       f"{p['wiki_kl_delta']:.4f} | {p['wiki_nll_delta']:.4f} | {p['heldout_dose_gap']:.5f} |")
    txt.extend(["", "CSV 保留各臂的预注册线性预测和真实有限剂量结果。汇总 JSON 单列开发和留出剂量匹配状态，"
                "也保留缓存 echo、重新读取反馈和移除、翻转、交换关键时序分量的结果。", ""])
    (out/"REPORT_ZH.md").write_bytes("\n".join(txt).encode("utf-8"))
