"""Reduce the completed E2 geometry bank without changing its input population."""
import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

from e1_atlas import TASKS, atomic, json_read


ARMS = {"Best_ZeroLabel_4096", "FixW_MeanMu_2048", "fixed_amplitude", "random_norm_matched"}
ECHO = {"native", "first_only", "second_only", "positive_double", "feedback_signed",
        "feedback_swapped", "echo_swapped", "same_boundary_exact_cancel"}


def triple(x):
    return np.quantile(x, [.05,.5,.95]).tolist()


def outcomes(rows, task):
    result = {
        "mean_dose": mean(r["dose"] for r in rows),
        "dose_q05_q50_q95": triple([r["dose"] for r in rows]),
        "max_input_mean_dose": max(r["dose"] for r in rows),
        "max_token_peak": max(r["peak"] for r in rows),
        "mean_input_kl": mean(r["kl"] for r in rows),
    }
    if task == "wiki":
        n = sum(r["observed_tokens"] for r in rows)
        result["nll"] = sum(r["observed_tokens"]*r["nll"] for r in rows)/n
        result["token_weighted_kl"] = sum(r["observed_tokens"]*r["kl"] for r in rows)/n
    else:
        result.update(mean_margin=mean(r["margin"] for r in rows), mean_option_loss=mean(r["loss"] for r in rows),
                      correct=sum(r["gold"] == r["pred"] for r in rows))
    return result


def launch_summary(args):
    station_plan = json_read(args.atlas/"E1_DEVELOPMENT_SITE_LOCK.json")
    cohort = json_read(args.atlas/"COHORTS.json")
    out = {"cohort":"mechanism_holdout","cells":{}}
    for task in getattr(args,"tasks",TASKS):
        expected_ids = cohort[task]["mechanism_holdout"]
        out["cells"][task] = {}
        for depth, selection in station_plan.items():
            sites = selection["up_to_four_response_sites"]
            ids = []
            ranks = defaultdict(list)
            finite = defaultdict(list)
            secants = defaultdict(list)
            echo = defaultdict(list)
            for file in sorted(args.results.glob(f"{task}_k{depth}_*.json")):
                item = json_read(file)
                block = item["items"]
                if (item["task"], item["depth"], item["population"], item["sites"]) != (
                    task,int(depth),"mechanism_holdout",sites
                ) or set(item["arms"]) != ARMS:
                    raise ValueError(f"E2 lock mismatch in {file}")
                ids.extend(block)
                for method, arm in item["arms"].items():
                    for metric in ("hidden","fisher_logits"):
                        a = arm[metric]
                        for basis in ("raw","column_normalized"):
                            for stat in ("effective_rank","stable_rank","participation_ratio","singular_values"):
                                values = a[basis][stat]
                                if len(values) != len(block):
                                    raise ValueError(f"Missing per-input response in {file}")
                                ranks[method,metric,basis,stat].extend(values)
                    for site, comparisons in arm["half_probe_response_check"].items():
                        for metric in ("hidden","logits"):
                            secants[method,site,metric].extend(comparisons[metric]["relative_to_response"])
                    wanted = 6 if len(selection["primary_sites"])==2 else 0
                    if len(arm.get("finite_dose", ())) != wanted:
                        raise ValueError(f"Finite-dose condition count differs in {file}")
                    for arms in arm.get("finite_dose", ()):
                        pair = tuple(sorted((int(k),float(v)) for k,v in arms["coefficients"].items()))
                        if [r["id"] for r in arms["rows"]] != block:
                            raise ValueError(f"Finite-dose identities differ in {file}")
                        finite[method,pair].append(arms)
                wanted_gaps = {j for j in (1,2,3) if 1+j<int(depth)}
                if {a["gap"] for a in item["echo"]} != wanted_gaps:
                    raise ValueError(f"Echo gaps differ in {file}")
                for record in item["echo"]:
                    if set(record["controls"])!=ECHO:
                        raise ValueError(f"Missing echo controls in {file}")
                    if any([r["id"] for r in arm] != block for arm in [record["rows"], *record["controls"].values()]):
                        raise ValueError(f"Echo pair identities differ in {file}")
                    echo[record["gap"]].append(record)
            if ids != expected_ids:
                raise ValueError(f"Incomplete E2 bank for {task}/K{depth}: {len(ids)}/{len(expected_ids)}")
            metrics = []
            for (method,metric,basis,stat), values in sorted(ranks.items()):
                metrics.append({"method":method,"metric":metric,"scale":basis,"stat":stat,"n":len(values),
                                "q05_q50_q95":np.quantile(values,[.05,.5,.95],axis=0).tolist()})
            dose_table = []
            for (method,pair), blocks in sorted(finite.items()):
                rows = [r for b in blocks for r in b["rows"]]
                dose_table.append({"method":method,"schedule":dict(pair),"metrics":outcomes(rows,task),
                                   **{f"{m}_relative_error_q05_q50_q95":triple(
                                       [r for b in blocks for r in b[m]["relative_to_response"]])
                                      for m in ("hidden","logits")}})
            echo_table = {}
            for gap, blocks in sorted(echo.items()):
                echo_table[gap] = {
                    key: triple([v for b in blocks for v in b[key]])
                    for key in ("local_echo_norm","tangent_norm","local_error_norm",
                                "second_rounding_error","same_boundary_nominal_two_pulse_budget")
                }
                echo_table[gap]["metrics"] = {
                    method:outcomes([r for b in blocks for r in (b["rows"] if method=="cached_echo" else b["controls"][method])],task)
                    for method in sorted(ECHO | {"cached_echo"})
                }
            out["cells"][task][depth] = {
                "n":len(ids),"sites":sites,"spectra":metrics,"finite_response":dose_table,
                "echo_by_gap":echo_table,"half_probe_checks":[
                    {"method":key[0],"site":int(key[1]),"metric":key[2],"relative_error_q05_q50_q95":triple(values)}
                    for key,values in sorted(secants.items())
                ],
            }
    atomic(args.output,out)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("atlas","results","output"):
        parser.add_argument(f"--{name}",type=Path,required=True)
    launch_summary(parser.parse_args())
