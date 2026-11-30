"""Independently verify the archived cross-ICA mapping and input pairing on CPU."""
import ast
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import median
import time
import unicodedata

import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path("results")
CROSS = ROOT / "cross_ica"
BASE = "ouro-1.4b-base"
TASKS = ("arc_c", "wiki103", "prontoqa_6")
VIEWS = ("original", "fact_flip", "paraphrase")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def take_functions(path, names, namespace):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    functions = [item for item in tree.body if isinstance(item, ast.FunctionDef) and item.name in names]
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), "exec"), namespace)
    return [namespace[name] for name in names]


def gold_and_score(row, source, task):
    if task == "wiki103":
        assert type(row["tokens"]) is int and row["tokens"] > 0
        assert math.isfinite(row["nll"]) and math.isfinite(row["kl"])
        return -row["nll"]
    scores = row["scores"]
    assert len(scores) == len(source["options"]) and all(math.isfinite(value) for value in scores)
    gold = source["gold"]
    margin = scores[gold] - np.logaddexp.reduce([s for idx, s in enumerate(scores) if idx != gold])
    assert row["gold"] == gold and row["pred"] == max(range(len(scores)), key=scores.__getitem__)
    assert math.isclose(row["margin"], margin, rel_tol=2e-6, abs_tol=2e-5)
    return row["margin"]


def canonical_proof(row, norm_text):
    context, query, _ = row["question"].splitlines()
    facts = [norm_text(re.sub(r"^(Each|Every)\s+", "", sent.strip(), flags=re.I))
             for sent in context.split(".") if sent.strip()]
    return norm_text(query), tuple(sorted(facts))


def wiki_articles(raw):
    import pyarrow.parquet as pq

    source = Path("inputs/wiki103_validation.parquet")
    paragraphs = pq.read_table(source, columns=["text"]).column(0).to_pylist()
    header = None
    articles = []
    for index, line in enumerate(paragraphs):
        if re.fullmatch(r"=\s+[^=].*?\s+=", line.strip()):
            header = index
        articles.append(header)
    by_role = {}
    for role, rows in raw.items():
        indices = [int(row["id"].rsplit("/", 1)[1]) for row in rows]
        assert all(paragraphs[i].strip() == row["text"] and articles[i] is not None
                   for i, row in zip(indices, rows, strict=True))
        by_role[role] = [articles[i] for i in indices]
    shared = set(by_role["discover"]) & set(by_role["confirm"])
    return {"source_sha": sha(source), "article_counts": {k: len(set(v)) for k, v in by_role.items()},
            "articles_shared": len(shared), "paragraphs_in_shared_articles":
            {k: sum(i in shared for i in v) for k, v in by_role.items()}}


def load_panels():
    (norm_text,) = take_functions(Path("code/circuits.py"), ("norm_text",),
                                  {"re": re, "unicodedata": unicodedata})
    interpret, _ = take_functions(Path("code/semantic.py"), ("interpret", "class_word"), {"re": re})
    manifest = read(ROOT / "FULL_COHORTS.json")
    result, checks = {}, {}
    for task in TASKS:
        sources = {role: ROOT / "panels" / split / f"{task}.json" for role, split in
                   (("discover", "discovery"), ("confirm", "full_confirmation"))}
        raw = {role: read(path) for role, path in sources.items()}
        for role, rows in raw.items():
            ids = [row["id"] for row in rows]
            assert ids == manifest[task]["discovery" if role == "discover" else "confirmation"]
            assert len(ids) == len(set(ids)), (task, role, "duplicate ID")
        parent_a = {row["id"] for row in raw["discover"]}
        parent_b = {row["id"] for row in raw["confirm"]}
        field = "text" if task == "wiki103" else "question"
        values = {role: Counter(norm_text(row[field]) for row in rows) for role, rows in raw.items()}
        check = {
            "panel_sha": {role: sha(path) for role, path in sources.items()},
            "n": {role: len(rows) for role, rows in raw.items()},
            "overlapping_parent_ids": len(parent_a & parent_b),
            "overlapping_original_texts": len(values["discover"].keys() & values["confirm"].keys()),
            "duplicate_original_text_rows": {role: sum(n - 1 for n in found.values())
                                             for role, found in values.items()},
        }
        if task != "prontoqa_6":
            for role, rows in raw.items():
                result[role, task, "original"] = rows
            if task == "wiki103":
                check["articles"] = wiki_articles(raw)
        else:
            text_by_view, logical_by_view = {}, {}
            for role, rows in raw.items():
                cases = [case[0] for row in rows if (case := interpret(row)) is not None]
                for view in VIEWS:
                    records = [case[view] for case in cases]
                    result[role, task, view] = records
                    assert [r["id"] for r in records] == [case["original"]["id"] for case in cases]
                    if view == "fact_flip":
                        assert [r["gold"] for r in records] == [1 - case["original"]["gold"] for case in cases]
                    else:
                        assert [r["gold"] for r in records] == [case["original"]["gold"] for case in cases]
                    text_by_view[role, view] = {norm_text(r["question"]) for r in records}
                    logical_by_view[role, view] = {canonical_proof(r, norm_text) for r in records}
            check["n_proof_checked"] = {role: len(result[role, task, "original"]) for role in raw}
            check["overlap_across_views"] = {
                f"{a}_vs_{b}": {
                    "text": len(text_by_view["discover", a] & text_by_view["confirm", b]),
                    "surface_canonical_proof": len(logical_by_view["discover", a] & logical_by_view["confirm", b]),
                } for a in VIEWS for b in VIEWS}
        checks[task] = check
    return result, checks


def observed(cross, panels, model, role, axes):
    root = cross / model
    scores = {component: [] for component in axes}
    inputs = {}
    file_times = []
    manifest = hashlib.sha256()
    completed = root / f"{role.upper()}_COMPLETE.json"
    if completed.exists():
        assert read(completed) == read(root / "AXES.json")
    for (panel_role, task, view), cases in panels.items():
        if panel_role != role:
            continue
        folder = root / role / task / view
        chunks = sorted(folder.glob("batch_*.json"))
        deltas = {component: [] for component in axes}
        total = 0
        for path in chunks:
            content = path.read_bytes()
            payload = json.loads(content)
            manifest.update(f"{task}/{view}/{path.name}\0{hashlib.sha256(content).hexdigest()}\n".encode())
            assert int(path.stem.split("_")[1]) == total
            total_end = total + len(payload["ids"])
            expected = cases[total:total_end]
            ids = [r["id"] for r in expected]
            assert payload["ids"] == ids
            outputs = payload["outputs"]
            assert set(outputs) == {"native", "full", *axes}
            scores_per_arm = {}
            for arm, rows in outputs.items():
                assert [r["id"] for r in rows] == ids, (model, role, task, view, path.name, arm)
                scores_per_arm[arm] = [gold_and_score(r, src, task) for r, src in zip(rows, expected, strict=True)]
            if task == "wiki103":
                for rows in outputs.values():
                    assert [r["tokens"] for r in rows] == [r["tokens"] for r in outputs["native"]]
            for component in axes:
                deltas[component].extend(np.asarray(scores_per_arm[component]) - scores_per_arm["native"])
            total = total_end
            file_times.append(path.stat().st_mtime)
        if completed.exists():
            assert total == len(cases), (model, role, task, view, total, len(cases))
        for component in axes:
            if total:
                scores[component].append(float(np.mean(deltas[component])))
        inputs[f"{task}/{view}"] = total
    return scores, inputs, file_times, completed.exists(), manifest.hexdigest()


def basis_stability(model, binding):
    basis = (ROOT / "ica/bases/raw" if model == BASE else CROSS / model / "basis")
    path = basis / "ICA_512_DIAGNOSTICS.json"
    record = read(path)
    projection = record["basis_comparison"]["ica"]["axis_projections"][Path(binding["checkpoint"]).stem]
    assert binding["indices"] == [i for i, _ in projection["top"][:8]]
    curve = record["fastica_curve"]
    residual = curve[-1]["max_sign_invariant_change"]
    assert record["converged"] == (residual < 1e-3)
    return {"diagnostics_sha": sha(path), "checkpoint": binding["checkpoint"], "iterations": len(curve),
            "last_change": residual, "converged": record["converged"],
            "median_document_fold_abs_cosine": median(record["doc_fold_direction_cosines"]),
            "unit_axis_outside_512_space_l2": projection["unexplained_residual_norm"]}


def main():
    panels, overlaps = load_panels()
    path = CROSS / "FUNCTIONAL_ALIGNMENT_LOCK.json"
    lock = read(path)
    models = [BASE, *lock["mapping"]]
    discs, confs, counts, bases = {}, {}, {}, {}
    discovery_times, confirm_times = [], []
    for model in models:
        binding = read(CROSS / model / "AXES.json")
        axes = [f"component_{i}" for i in binding["indices"]]
        assert len(axes) == len(set(axes)) == 8
        bases[model] = basis_stability(model, binding)
        discs[model], dcnt, dtimes, d_complete, dsha = observed(CROSS, panels, model, "discover", axes)
        confs[model], ccnt, ctimes, c_complete, csha = observed(CROSS, panels, model, "confirm", axes)
        assert d_complete and set(discs[model]) == set(lock["discovery_fingerprints"][model])
        counts[model] = {"discover": dcnt, "confirm": ccnt, "confirm_complete": c_complete,
                         "discovery_raw_digest": dsha, "confirmation_raw_digest": csha}
        discovery_times.extend(dtimes)
        confirm_times.extend(ctimes)
    drift = max(abs(a-b) for model in models for axis in discs[model] for a,b in
                zip(discs[model][axis], lock["discovery_fingerprints"][model][axis], strict=True))
    assert drift <= 1e-12
    scale = np.concatenate([np.asarray(list(discs[key].values())) for key in models]).std(0).clip(1e-8)
    np.testing.assert_allclose(scale, lock["feature_scales"], rtol=1e-12, atol=1e-12)
    x = np.asarray(list(discs[BASE].values())) / scale
    heldout = {}
    for model, matching in lock["mapping"].items():
        y = np.asarray(list(discs[model].values())) / scale
        loss = np.linalg.norm(x[:, None, :] - y[None, :, :], axis=-1)
        ii, jj = linear_sum_assignment(loss)
        reconstructed = [[list(discs[BASE])[i], list(discs[model])[j]] for i,j in zip(ii,jj,strict=True)]
        assert matching == reconstructed
        if not (counts[model]["confirm_complete"] and counts[BASE]["confirm_complete"]):
            continue
        xx = np.asarray([confs[BASE][left] for left, _ in matching]) / scale
        yy = np.asarray([confs[model][right] for _, right in matching]) / scale
        heldout[model] = {
            "matched": float(np.abs(xx-yy).mean()),
            "rotations": [float(np.abs(xx-np.roll(yy, k, axis=0)).mean()) for k in range(1, len(yy))],
            "sign_equal": int((np.sign(xx)==np.sign(yy)).sum()),
            "both_zero": int(((xx==0)&(yy==0)).sum()),
            "sign_total": int(xx.size),
        }
    if (reported_path := CROSS / "CROSS_MODEL_FUNCTIONAL_ALIGNMENT.json").exists():
        report = read(reported_path)
        assert set(report) == set(heldout)
        for model, values in heldout.items():
            registered = report[model]
            assert math.isclose(values["matched"], registered["mean_abs_distance_matched"], abs_tol=1e-12)
            assert math.isclose(float(np.mean(values["rotations"])), registered["mean_abs_distance_rotated"], abs_tol=1e-12)
            assert math.isclose(values["sign_equal"] / values["sign_total"], registered["sign_agreement_matched"], abs_tol=1e-12)
            assert registered["heldout_fingerprints"] == confs[model]
    print(json.dumps({"clock_utc": time.strftime("%FT%TZ", time.gmtime()), "lock_sha": sha(path),
                      "discovery_data_drift": drift, "discovery_last_epoch": max(discovery_times),
                      "lock_epoch": path.stat().st_mtime,
                      "confirmation_first_epoch": min(confirm_times) if confirm_times else None,
                      "panel_overlap": overlaps, "bases": bases, "counts": counts, "heldout": heldout}, indent=2))


if __name__ == "__main__":
    main()
