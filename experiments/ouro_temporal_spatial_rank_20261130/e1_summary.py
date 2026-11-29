"""Aggregate the three E1 atlases and select the development-only station pair."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean

import numpy as np

from e1_atlas import TASKS, DEPTHS, atomic, conditions, json_read


def identity(entry):
    return entry["depth"], entry["site"], entry["method"], entry["alpha"]


def summarize(directory):
    config = json_read(directory / "E1_CONFIG.json")
    spec = json_read(directory / "COHORTS.json")
    out = {}
    for task in TASKS:
        cells = defaultdict(list)
        prefixes = defaultdict(list)
        seen = []
        expected = {(k, None, "native", 0) for k in DEPTHS}
        expected.update((k, *args) for k in DEPTHS for args in conditions(k))
        for file in sorted(directory.glob(f"{task}_[0-9][0-9][0-9][0-9].json")):
            shard = json_read(file)
            if shard["config"] != config:
                raise ValueError(f"Protocol mismatch in {file}")
            keys = [identity(entry) for entry in shard["results"]]
            if set(keys) != expected or len(keys) != len(expected):
                raise ValueError(f"Missing or duplicate E1 arm in {file}")
            seen.extend(shard["ids"])
            for entry in shard["results"]:
                key = identity(entry)
                if [row["id"] for row in entry["rows"]] != shard["ids"]:
                    raise ValueError(f"Paired row order differs in {file}: {key}")
                cells[key].extend(entry["rows"])
                prefixes[key].append((entry.get("prefix_max_abs"), entry.get("write_max_abs")))
        if seen != spec[task]["development"]:
            raise ValueError(f"Incomplete cohort for {task}: {len(seen)}/{len(spec[task]['development'])}")
        table = []
        for (depth, site, method, alpha), rows in cells.items():
            real = [row["dose"] for row in rows]
            measured = [(p, w) for p, w in prefixes[depth, site, method, alpha] if p is not None]
            cell = {
                "depth": depth, "site": site, "method": method, "alpha": alpha, "n": len(rows),
                "horizon": None if not site else depth-site, "site_fraction": None if not site else site/depth,
                "last_loop": site == depth-1 if depth > 1 else False,
                "observed_tokens": sum(v["observed_tokens"] for v in rows),
                "dose_mean": mean(real), "dose_quantiles_05_50_95": np.quantile(real, [.05, .5, .95]).tolist(),
                "dose_max_input_mean": max(real), "peak_single_token": max(row["peak"] for row in rows),
                "saturation_mean": mean(row["saturation"] for row in rows),
                "kl_native_to_intervention_per_input": mean(row["kl"] for row in rows),
                "fixed_origin_prefix_max_abs": max(p for p, _ in measured) if measured else None,
                "fixed_origin_write_max_abs": max(w for _, w in measured) if measured else None,
            }
            if task == "wiki":
                den = cell["observed_tokens"]
                cell["nll"] = sum(r["nll"]*r["observed_tokens"] for r in rows)/den
                cell["delta_nll"] = sum(r.get("delta_nll", 0)*r["observed_tokens"] for r in rows)/den
                cell["kl_native_to_intervention_per_token"] = sum(r["kl"]*r["observed_tokens"] for r in rows)/den
            else:
                hits = [r["pred"] == r["gold"] for r in rows]
                native_hits = [r.get("native_pred", r["pred"]) == r["gold"] for r in rows]
                cell.update(correct=sum(hits), accuracy=mean(hits),
                            rescued=sum(h and not n for h,n in zip(hits,native_hits)),
                            damaged=sum(n and not h for h,n in zip(hits,native_hits)),
                            answer_changes=sum(r["pred"] != r.get("native_pred", r["pred"]) for r in rows),
                            delta_margin=mean(r.get("delta_margin", 0) for r in rows),
                            delta_loss=mean(r.get("delta_loss", 0) for r in rows))
            table.append(cell)
        out[task] = table
    return out


def choose(out):
    """Compare v6-scaled task log-losses across protocols on the development only.

    Pair the best positive single station with the distinct Wiki-Fisher anchor:
    maximize task gain per sqrt(KL) among the other stations at positive half-dose.
    The rule fixes station choice; E2/E3 decide whether any complement is useful.
    """
    source = "Best_ZeroLabel_4096"
    dev = {}
    for depth in DEPTHS[1:]:
        entries = [(task, row) for task in TASKS for row in out[task]
                   if row["depth"] == depth and row["method"] == source and row["alpha"] == 0.5]
        metrics = {}
        for site in range(1, depth):
            arm = {task: row for task,row in entries if row["site"] == site}
            gain = -mean(arm[task]["delta_loss"] for task in TASKS[:-1])
            metrics[site] = (gain, arm["wiki"]["kl_native_to_intervention_per_token"])
        first = max(metrics, key=lambda s: (metrics[s][0], -s))
        rest = [s for s in metrics if s != first]
        rest.sort(key=lambda s: (metrics[s][0]/max(metrics[s][1], 1e-12)**.5, -s), reverse=True)
        dev[depth] = {"best_single_in_half_dose_loss": first, "primary_sites": [first, *rest[:1]],
                      "up_to_four_response_sites": [first, *rest[:3]], "station_metrics": metrics}
    return dev


def plots(out, output):
    import matplotlib.pyplot as plt
    methods = ("Best_ZeroLabel_4096", "Pareto_ZeroNLL_4096", "FixW_MeanMu_2048")
    for view, filt, axis in (
        ("fixed_origin", lambda u: u["site"] == 1, "horizon"),
        ("relative_position", lambda u: bool(u["site"]), "site_fraction"),
        ("historical_last_loop", lambda u: u["last_loop"], "depth"),
    ):
        fig, panels = plt.subplots(2, 2, figsize=(9.2, 5.8), layout="constrained")
        for ax, task in zip(panels.flat, TASKS):
            for name, style in zip(methods, ("o-", "s--", "^-.")):
                points = sorted((x for x in out[task] if x["method"] == name and x["alpha"] == 1 and filt(x)),
                                key=lambda x: (x[axis], x["depth"]))
                if view == "relative_position":
                    for depth in DEPTHS[1:]:
                        subset = [x for x in points if x["depth"] == depth]
                        ax.plot([x[axis] for x in subset], [x["delta_nll" if task=="wiki" else "delta_loss"] for x in subset],
                                style, alpha=.22 + .08*depth, label=name if depth == 8 else None)
                else:
                    ax.plot([x[axis] for x in points], [x["delta_nll" if task=="wiki" else "delta_loss"] for x in points],
                            style, label=name)
            ax.axhline(0, color="0.75", linewidth=.9)
            ax.set(title=task.upper(), xlabel=axis.replace("_", " "), ylabel="ΔNLL" if task=="wiki" else "Δ option loss")
        panels[0,0].legend(frameon=False, fontsize=7)
        fig.savefig(output / f"E1_{view}.pdf")
        plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    args = p.parse_args()
    rows = summarize(args.directory)
    atomic(args.directory / "E1_ATLAS_SUMMARY.json", rows)
    atomic(args.directory / "E1_DEVELOPMENT_SITE_LOCK.json", choose(rows))
    plots(rows, args.directory)
    print("E1 summary and development-selected stations written")
