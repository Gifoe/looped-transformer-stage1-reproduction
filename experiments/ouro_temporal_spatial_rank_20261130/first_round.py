"""Verify the published E1–E8 evidence and write the first-round synthesis."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
import subprocess
import tarfile


BRANCH="refs/heads/research/temporal-spatial-rank-20261130"
GITHUB="https://github.com/Gifoe/looped-transformer-stage1-reproduction"
TASKS=("arc","csqa","mmlu","wiki")
OFFICIAL7=("arc_challenge","arc_easy","sciq","mmlu","hellaswag","winogrande","piqa")
CODE={1:("e1_atlas.py","e1_summary.py","run_e1.sh"),2:("e2_geometry.py","e2_summary.py","e2_release.py"),
      3:("e3_fit.py","e3_run.py","e3_release.py"),4:("e4_train.py","e4_transport.py","e4_release.py","run_arc_archived.py",
                                                     "recover_training_bank.py","prepare_teacher.py"),
      5:("e5_protocol.py","e5_deployment.py","e5_depth.py","e5_item_forecast.py","e5_release.py"),
      6:("e6_supervision.py","e6_mechanism.py","e6_release.py"),7:("e7_eval.py","e7_report.py","formal_release.py"),
      8:("e8_fit.py","e8_eval.py","e8_mechanism.py","e8_report.py","formal_release.py")}


class Published:
    def __init__(self,revision):
        self.directory=Path(__file__).resolve().parent
        self.repo=Path(self.git("rev-parse","--show-toplevel").decode().strip())
        self.prefix=self.directory.relative_to(self.repo).as_posix()
        self.revision=self.git("rev-parse",f"{revision}^{{commit}}").decode().strip()
        remote=self.git("ls-remote","origin",BRANCH).decode().strip().split()
        if not remote or remote[0]!=self.revision:
            raise ValueError("The selected evidence commit must match the verified GitHub branch head")
        self.entries=set(self.git("ls-tree","-r","--full-tree","--name-only",self.revision,"--",self.prefix).decode().splitlines())

    def git(self,*command):
        return subprocess.check_output(["git",*command],cwd=self.directory)

    def require(self,path):
        full=f"{self.prefix}/{path}"
        if full not in self.entries:
            raise ValueError(f"Published evidence is incomplete at {path}")
        return full

    def read(self,path):
        return self.git("show",f"{self.revision}:{self.require(path)}")

    def record(self,path):
        return json.loads(self.read(path))

    def digest(self,path):
        spec=f"{self.revision}:{self.require(path)}"
        hashed=sha256()
        count=0
        with subprocess.Popen(["git","show",spec],cwd=self.directory,stdout=subprocess.PIPE) as child:
            for block in iter(lambda:child.stdout.read(1<<20),b""):
                count+=len(block)
                hashed.update(block)
            if child.wait():
                raise ValueError(f"Cannot read the published blob {path}")
        return {"bytes":count,"sha256":hashed.hexdigest()}


def audit_e1(published):
    base="results/e1"
    cells=published.record(f"{base}/E1_ATLAS_SUMMARY.json")
    ordering=published.record(f"{base}/COHORTS.json")
    if b"E1_ATLAS_MEASUREMENTS_COMPLETE" not in published.read(f"{base}/run.log").splitlines():
        raise ValueError("E1 completion marker is missing")
    for name in ("E1_CONFIG.json","E1_DEVELOPMENT_SITE_LOCK.json","E1_fixed_origin.pdf","E1_historical_last_loop.pdf",
                 "E1_relative_position.pdf","REPORT_ZH.md"):
        published.require(f"{base}/{name}")
    with tarfile.open(fileobj=BytesIO(published.read(f"{base}/E1_PER_ITEM.tar.gz"))) as archive:
        for t in TASKS:
            full=json.load(archive.extractfile(f"{t}.json"))
            if [r["id"] for r in full]!=ordering[t]["development"]+ordering[t]["mechanism_holdout"]:
                raise ValueError(f"E1 cohort mismatch for {t}")
            seen=[]
            for name in sorted(n for n in archive.getnames() if n.startswith(f"{t}_")):
                payload=json.load(archive.extractfile(name))
                if len(payload["results"])!=len(cells[t]) or any([r["id"] for r in c["rows"]]!=payload["ids"] for c in payload["results"]):
                    raise ValueError(f"E1 interventions missing for {name}")
                seen.extend(payload["ids"])
            if seen!=ordering[t]["development"] or len(cells[t])!=345:
                raise ValueError(f"E1 development coverage changed for {t}")
    return cells


def audit(published):
    stages={}
    for index,code in CODE.items():
        for path in code:
            published.require(path)
        stage=f"e{index}"
        base=f"results/{stage}"
        if index==1:
            stages[stage]=audit_e1(published)
            continue
        manifest=published.record(f"{base}/E{index}_RELEASE.json")
        if manifest["status"]!=f"COMPLETE_E{index}" or not manifest["files"]:
            raise ValueError(f"E{index} has no complete published release")
        for name,value in manifest["files"].items():
            safe=PurePosixPath(name)
            if safe.is_absolute() or ".." in safe.parts or published.digest(f"{base}/{name}")!=value:
                raise ValueError(f"Published artifact differs from E{index} release at {name}")
        published.require(f"{base}/REPORT_ZH.md")
        stages[stage]=manifest
    if (stages["e2"]["source_shards"]!=168 or stages["e3"]["arms"]!=50 or stages["e4"]["jointly_trained_cells"]!=19
        or stages["e5"]["depths"]!=list(range(1,9)) or stages["e5"]["predicted_depths"]!=[3,5,7]
        or len(stages["e6"]["training"])!=10 or len(stages["e6"]["read_at_equal_dose"])!=7
        or stages["e7"]["arms"]!=18 or len(stages["e7"]["panels"])!=24
        or len(stages["e8"]["nonbase_depth_panels"])!=9):
        raise ValueError("Fixed experiment coverage does not match E1–E8 requirements")
    candidate=stages["e5"]["controller_sha256"]
    if stages["e7"]["candidate_performance"]["controller_sha256"]!=candidate:
        raise ValueError("The formal evaluation and prospective depth tests used different checkpoints")
    selection=published.record("results/e5/CANDIDATE_FREEZE.json")
    measured=stages["e6"]["files"]["E6_K4_DEPLOYMENT_DEVELOPMENT.json"]["sha256"]
    selected=selection["selection"]
    expected_peak=stages["e6"]["k4_candidate_physical_peaks"][f"{selected['key']}/{selected['variant']}"]
    if (selection["development_deployment_sha256"]!=measured
        or selected["dev_physical_total_token_peak"]!=expected_peak):
        raise ValueError("The selected candidate does not match its published K4 development dose evidence")
    return stages


def synthesize(published,stage):
    ref=f"{GITHUB}/tree/{published.revision}/{published.prefix}/results"
    citations=[f"[E{i}]({ref}/e{i})" for i in range(1,9)]
    e7=stage["e7"]["candidate_performance"]
    e7_core=published.record("results/e7/E7_CORE_REPORT.json")
    if e7_core["checkpoint_performance_checks"]!=e7:
        raise ValueError("E7 core report and evidence manifest have different performance verdicts")
    freeze=published.record("results/e5/CANDIDATE_FREEZE.json")
    selection=freeze["selection"]
    utility=published.record("results/e3/E3_CONFIRMATION_SUMMARY.json")["cells"]
    primary=[r for c in utility for r in c["fisher_signed_contrasts"] if r["contrast"]=="fisher_signed_minus_best_single"]
    e3_choices=[choice for depth in published.record("results/e3/E3_PRE_OUTCOME_FREEZE.json")["depths"].values()
                for choice in depth]
    choices_with_negative=sum(any(value<0. for value in choice["arms"]["fisher_signed"]["schedule"].values())
                              for choice in e3_choices)
    choices_with_feasible_fidelity=sum(choice["n_fisher_candidates_met_fidelity"]>0 for choice in e3_choices)
    geometry=published.record("results/e2/E2_MECHANISM_SUMMARY.json")["cells"]
    ranks={task:next(v["q05_q50_q95"][1] for v in geometry[task]["8"]["spectra"] if (
           v["method"],v["scale"],v["metric"],v["stat"])==("Best_ZeroLabel_4096","raw","fisher_logits","effective_rank")) for task in TASKS}
    e5=published.record("results/e5/E5_ITEM_FORECAST_RESULTS.json")["metrics"]
    e5_depth=published.record("results/e5/E5_DEPTH_SUMMARY.json")
    cross=published.record("results/e8/E8_COMPLETE.json")
    mark=lambda ok:"达标" if ok else "未达标"
    baselines=("Native",e7["best_historical_rank1"],e7["fixed_b0_best_comparable_member"])
    references=dict.fromkeys(name.removesuffix("_same_V6_replay") for name in baselines)
    comparison_to_native=e7_core["paired"]["Temporal_Rank1_vs_Native"]
    best_rank1=e7["best_historical_rank1"].removesuffix("_same_V6_replay")
    rank1_pair=e7_core["paired"][f"Temporal_Rank1_vs_{best_rank1}"]
    ranking_gap_task=min(OFFICIAL7,key=lambda t:rank1_pair[t]["delta_pp"])
    rank1_native=e7_core["paired"][f"{best_rank1}_vs_Native"][ranking_gap_task]
    temporal_native=comparison_to_native[ranking_gap_task]
    pairs=["| 同协议复跑对照 | Official7 差（pp，配对 95% 区间） | 救回 | 退化 | 最弱任务及差值（pp） |",
           "| --- | ---: | ---: | ---: | --- |"]
    for reference in references:
        matched=e7_core["paired"][f"Temporal_Rank1_vs_{reference}"]
        macro=matched["Official7_macro"]
        lo,hi=macro["stratified_paired_ci95_pp"]
        rescued=sum(matched[t]["rescued"] for t in OFFICIAL7)
        damaged=sum(matched[t]["damaged"] for t in OFFICIAL7)
        weakest=min(OFFICIAL7,key=lambda t:matched[t]["delta_pp"])
        pairs.append(f"| {reference} | {macro['delta_pp']:+.3f} [{lo:+.3f}, {hi:+.3f}] | {rescued} | {damaged} | "
                     f"{weakest} {matched[weakest]['delta_pp']:+.3f} |")
    spatial_rows=["| K4 单站点对照 | 参数量 | Official7 | 候选减对照（pp，配对 95% 区间） | 实写峰值（Official7） |",
                  "| --- | ---: | ---: | ---: | ---: |"]
    for reference in ("Single_Site_Rank2","Single_Site_Rank4","Single_Site_Rank8"):
        arm=e7_core["arms"][reference]
        macro=e7_core["paired"][f"Temporal_Rank1_vs_{reference}"]["Official7_macro"]
        lo,hi=macro["stratified_paired_ci95_pp"]
        peak=max(arm["tasks"][t]["physical_dose_total_token_peak"] for t in OFFICIAL7)
        spatial_rows.append(f"| {reference} | {arm['deployed_parameters']:,} | {100*arm['official7_macro']:.3f}% | "
                            f"{macro['delta_pp']:+.3f} [{lo:+.3f}, {hi:+.3f}] | {peak:.5f} |")
    candidate_peak=max(e7_core["arms"]["Temporal_Rank1"]["tasks"][t]["physical_dose_total_token_peak"] for t in OFFICIAL7)
    text=["# E1–E8 首轮总报告", "",
          f"冻结候选 `{selection['key']}`，版本 `{selection['variant']}`，K4 活跃站点数 {selection['q']}。"
          f"开发集最大实写剂量 {selection['dev_physical_total_token_peak']:.7f}。"
          f"同一批 WikiText 上，候选相对旧 Pareto 的 ΔNLL 差为 {selection['dev_wiki_excess_over_pareto']:+.6f}，"
          f"开发保真约束{mark(freeze['strict_dev_fidelity_met'])}。"
          f"检查点 SHA-256 `{e7['controller_sha256']}`。报告核验了 [GitHub 上的取证提交]({GITHUB}/commit/{published.revision})。", "",
          "## 性能和部署", "",
          f"Official7 为 {100*e7['official7_macro']:.5f}%，相对历史最强 Rank-1 {mark(e7['beats_best_historical_rank1'])}。"
          f"相对固定 B0 最强方法 `{e7['fixed_b0_best_comparable_member']}` 的变化为 {e7['b0_delta_pp']:+.5f} pp，"
          f"任务终点 {mark(e7['A_official7'])}。{citations[6]}", "",
          f"WikiText {mark(e7['B_wiki'])}，相对旧 Pareto 的 ΔNLL 差为 {e7['wiki_delta_nll_excess']:+.6f}。"
          f"数学生成 {mark(e7['C_generation'])}，GSM8K 与 MATH500 的差值分别为 "
          f"{e7['math_accuracy_delta_pp']['gsm8k']:+.4f} 和 {e7['math_accuracy_delta_pp']['math500']:+.4f} pp。"
          f"实际最大写入 {e7['physical_peak']:.7f}，部署约束 {mark(e7['D_deployment'])}。{citations[6]}", "",
          *pairs,"",f"救回和退化为七项逐题总计。Official7 差保留七项等权。{citations[6]}","",
          f"相对 `{best_rank1}` 差值最低的任务为 {ranking_gap_task}。"
          f"该任务中，原生答错的题由旧 Rank-1 和时序候选分别救回 {rank1_native['rescued']} 和 {temporal_native['rescued']} 道，"
          f"原生答对的题分别丢失 {rank1_native['damaged']} 和 {temporal_native['damaged']} 道。{citations[6]}","",
          "## 时间响应、任务效用和保真", "",
          f"E1 对照固定第一轮实际写入张量，只改变后续循环长度。E2 在 K8 测得同输入 Fisher 有效秩中位数 {', '.join(f'{t} {v:.3f}' for t,v in ranks.items())}。"
          f"这为末端观测空间中的多方向响应提供证据。任务可用性需结合有限剂量结果。{citations[0]} {citations[1]}", "",
          f"E3 有 {sum(r['heldout_dose_gap_within_2pct_of_dev_target'] for r in primary)}/{len(primary)} 个对照达到留出剂量容差。"
          f"Fisher 组合相对最强单站点有 {sum(r['paired_utility_ci95'][0]>0. for r in primary)} 组效用区间全为正，"
          f"有 {sum(r['paired_utility_ci95'][1]<0. for r in primary)} 组全为负。"
          f"{choices_with_negative}/{len(e3_choices)} 个 Fisher 方案含负系数。"
          f"有 {choices_with_feasible_fidelity}/{len(e3_choices)} 组能找到同时满足两条开发保真上限的 Fisher 候选。{citations[2]}", ""]
    for name,row in stage["e4"]["matched_rank_time_contrasts"].items():
        lo,hi=row["paired_ci95"]
        accuracy=row["paired_accuracy"]
        accuracy_lo,accuracy_hi=accuracy["ci95_pp"]
        dose_gap=100*row["held_development_dose_gap_fraction"]
        text.extend([f"E4 `{name}` 的任务效用差为 {row['delta_gain']:+.5f}，配对区间 [{lo:+.5f}, {hi:+.5f}]，"
                     f"正确率差为 {accuracy['delta_pp']:+.2f} pp，配对区间 [{accuracy_lo:+.2f}, {accuracy_hi:+.2f}]。"
                     f"留出样本的平均实际剂量差占共同目标 {dose_gap:+.2f}%，2% 公差"
                     f"{mark(row['within_held_development_dose_tolerance'])}。{citations[3]}", ""])
    text.extend([*spatial_rows,"",f"E7 此处使用各臂的冻结部署配置。K4 训练均为 860 道 ARC 题和 840 次更新。"
                 f"候选在同一 Official7 题集上的实写峰值为 {candidate_peak:.5f}。"
                 f"等剂量结论以 E4 的留出剂量检查为准。{citations[6]}",""])
    text.extend(["## 未见深度和逐题预测", ""])
    for bank,attempts in e5.items():
        n=sum(r["n"] for r in attempts)
        averages=[sum(r["n"]*r[k] for r in attempts)/n for k in ("conditional_item_mae","task_constant_item_mae")]
        rankings=[]
        for estimator in ("relative_boundary_response_forecast","even_depth_interpolation_forecast"):
            rows=[r for r in e5_depth["prediction_errors"][bank] if r["estimator"]==estimator]
            rankings.append(f"{sum(r['top_predicted']==r['top_measured'] for r in rows)}/{len(rows)}")
        curves=e5_depth["accuracy_and_device_time_curves"][bank]
        accuracy={name:{r["K"]:r["equal_task_mean_accuracy"] for r in curves[name]}
                  for name in ("temporal","independent_old_rule_refit")}
        gaps=[100*(accuracy["temporal"][k]-accuracy["independent_old_rule_refit"][k]) for k in (3,5,7)]
        text.extend([f"`{bank}` 的条件逐题模型和任务常量模型 MAE 分别为 {averages[0]:.5f}、{averages[1]:.5f}，"
                     f"符号命中分别为 {sum(r['conditional_temporal_sign_hits'] for r in attempts)}/{n}、"
                     f"{sum(r['constant_temporal_sign_hits'] for r in attempts)}/{n}。"
                     f"机制模型和简单深度插值的最优方案命中分别为 {rankings[0]}、{rankings[1]}。"
                     f"K3、K5、K7 相对同深度独立重训的单站点方法的准确率差依次为 "
                     f"{'、'.join(f'{gap:+.2f}' for gap in gaps)} pp。{citations[4]}", ""])
    context=stage["e6"]["matched_context"]
    learned,fisher=(stage["e6"]["read_at_equal_dose"][k] for k in ("learned_read","fisher_axis"))
    learned_response,fisher_response=(sum(a["hidden_response"][t] for t in TASKS[:-1])/3 for a in (learned,fisher))
    fisher_lo,fisher_hi=fisher["gain_minus_learned_ci95"]
    text.extend([f"E6 长度匹配上下文的干预差为 {context['related_minus_unrelated_treatment_loss']:+.5f}，"
                 f"配对区间 [{context['paired_ci95'][0]:+.5f}, {context['paired_ci95'][1]:+.5f}]。"
                 f"Fisher 与学得方向的平均实写剂量分别为 {fisher['dose']:.5f}、{learned['dose']:.5f}，"
                 f"任务平均相对隐藏响应分别为 {fisher_response:.5f}、{learned_response:.5f}。"
                 f"Fisher 的任务效用低 {learned['utility_gain']-fisher['utility_gain']:.5f}，"
                 f"按 Fisher 减学得方向计算的配对区间为 [{fisher_lo:+.5f}, {fisher_hi:+.5f}]。{citations[5]}", "", "## 跨骨干适用条件", ""])
    for row in cross["main_table"]:
        name=row["model"]
        lo,hi=row["paired_ci95_pp"]
        detail=""
        if name in cross["representative_and_negative_result_diagnostics"] and row["depth"]==cross["representative_and_negative_result_diagnostics"][name]["binding"]["K"]:
            diagnostic=cross["representative_and_negative_result_diagnostics"][name]["paired_fisher_signed_vs"]["best_single"]
            detail=f"，机制留出中 Fisher 组合相对最强单站点效用差 {diagnostic['task_utility_difference']:+.5f}"
        text.append(f"- {name}，深度 {row['depth']}，相对自身 Native {row['temporal_delta_vs_native_pp']:+.3f} pp [{lo:+.3f}, {hi:+.3f}]{detail}。{citations[7]}")
    text.extend(["", "## 归档与后续阶段", "", "八项固定实验的代码与产物已核验。负结果保留原阈值和对照。"
                 "后续研究须沿用 B0，并将封存的 Bank B 留到最终候选确定以后。",
                 "", " · ".join(citations), ""])
    return "\n".join(text)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--revision",default="HEAD")
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    published=Published(args.revision)
    text=synthesize(published,audit(published))
    temp=args.output.with_suffix(".partial")
    temp.write_text(text,encoding="utf-8")
    temp.replace(args.output)
