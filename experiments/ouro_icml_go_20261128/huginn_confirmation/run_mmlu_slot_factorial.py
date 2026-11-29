"""Freeze the reviewed population and the Huginn mechanism scorer's input geometry."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np

import run_huginn_confirmation as study
from mmlu_slot_factorial import EXPECTED_REQUEST_SHA, FREEZE_SHA, SCORER_SHA, SLOTS, digest_line, require
from mmlu_slot_factorial_effects import decompose, paired_primary
from mmlu_slot_factorial_scorer import build_shard, packing_digest, score_shard
from mmlu_slot_review_packet import DECISION_SHA, reconcile_review, review_packet, subject_candidates
from recover_candidate_stage2 import HuginnTokenizer, extract


ROOT = Path(__file__).resolve().parent
SOURCE = study.STAGE2 / "inputs" / "mmlu.jsonl"
SCORER = study.STAGE2 / "code" / "stage2_score.py"
LAYOUTS = [(c, a) for c in SLOTS for a in SLOTS]
IMPLEMENTATION = (
    "mmlu_slot_factorial.py", "mmlu_slot_factorial_scorer.py", "mmlu_slot_factorial_effects.py",
    "mmlu_slot_review_packet.py", "run_mmlu_slot_factorial.py",
)


def verified_panel(decision, reviews):
    require(len(reviews) > 0 and len(reviews) % 3 == 0,
            "Provide each review round as packet, reviewer A, reviewer B")
    pool = subject_candidates(SOURCE, decision)
    prior = []
    chain = []
    for offset in range(0, len(reviews), 3):
        documents = [p.read_bytes() for p in reviews[offset:offset + 3]]
        packet, a, b = [list(map(json.loads, document.splitlines())) for document in documents]
        expected = b"".join(map(digest_line, review_packet(pool, prior)))
        require(bool(packet) and expected == documents[0], "Blind review packet differs on replay")
        prior.extend(reconcile_review(packet, a, b))
        chain.append([sha256(doc).hexdigest() for doc in documents])
    require(not review_packet(pool, prior), "Both reviewers must finish the signed 57-subject panel")
    accepted = {row["id"] for row in prior if row["first_accept"] and row["second_accept"]}
    ids = [q.ident for _, rows in sorted(pool.items()) for q in rows if q.ident in accepted]
    require(len(ids) == len(accepted) == 684, "Signed panel must contain 684 accepted unique questions")
    source, found_sha = study.read_rows(SOURCE)
    require(found_sha == EXPECTED_REQUEST_SHA, "Input changed while selecting rows")
    by_id = {row["id"]: row for row in source}
    return [by_id[ident] for ident in ids], {
        "review_packet_and_two_decision_hashes": chain, "examined": len(prior), "accepted": len(ids),
        "both_rejected": sum(not r["first_accept"] and not r["second_accept"] for r in prior),
        "disagreement": sum(r["first_accept"] != r["second_accept"] for r in prior),
    }


def prepare(decision, reference, reviews):
    study.verify_exact(reference, FREEZE_SHA)
    study.verify_exact(SCORER, SCORER_SHA)
    original = study.read_json(reference)
    rows, review = verified_panel(decision, reviews)
    config = original["tasks"]["mmlu"]["config"]
    stage = extract(SCORER, "Request", "Work", "HarnessEncoder", "encode_rows", "compact_prefixes", "batch_work")
    tokenizer = HuginnTokenizer()
    shards, contents = [], []
    for shard, start in enumerate(range(0, len(rows), config["shard_size"])):
        chunk = rows[start:start + config["shard_size"]]
        seed = study.BASE_SEED + 10000 * shard
        _, blocks = build_shard(stage, tokenizer, chunk, config)
        identity = [block.layouts[0, 0] for block in blocks]
        tokens = sum(len(batch) * max(len(item.inp) for item in batch) for batch in identity)
        shards.append({
            "ids": [row["id"] for row in chunk], "base_seed": seed, "packing_sha256": packing_digest(blocks, seed),
            "identity_layout_batches": len(blocks), "identity_layout_padded_tokens": tokens,
        })
        contents.append(chunk)
    return {
        "decision_sha256": DECISION_SHA, "official_request_sha256": EXPECTED_REQUEST_SHA,
        "reference_sha256": FREEZE_SHA, "assets": original["source_assets"],
        "implementation_sha256": {name: study.sha256(ROOT / name) for name in IMPLEMENTATION},
        "runtime": original["runtime"], "controllers": original["controllers"],
        "config": config, "depth": study.DEPTH, "layouts": [list(key) for key in LAYOUTS],
        "reviews": review, "ordered_request_sha256": sha256(b"".join(map(digest_line, rows))).hexdigest(),
        "shards": shards,
    }, contents


def costs_match(costs, spec):
    k, t = spec["identity_layout_batches"], spec["identity_layout_padded_tokens"]
    expected = {"layout_forwards": 16*k, "padded_input_tokens": 16*t, "identity_repeat_forwards": k,
                "identity_repeat_tokens": t, "identity_reference_forwards": k, "identity_reference_tokens": t}
    return set(costs) == set(study.ARMS) and all(all(cost.get(key) == value for key, value in expected.items())
                                                  for cost in costs.values())


def commitment(rows):
    return sha256(b"".join(map(digest_line, rows))).hexdigest()


def read_shard(path, spec, content, runtime, freeze_sha):
    if not path.exists():
        return None
    result = study.read_json(path)
    rows = result["rows"]
    require(result["freeze_sha256"] == freeze_sha and result["runtime"] == runtime and
            result["packing_sha256"] == spec["packing_sha256"] and result["base_seed"] == spec["base_seed"] and
            result["identical_latent_states_and_identity_scores"] is True and costs_match(result["cost"], spec),
            f"Result receipt disagrees with frozen controls: {path.name}")
    require(commitment(rows) == result["rows_sha256"] and [row["id"] for row in rows] == spec["ids"] and
            [row["gold_content"] for row in rows] == [item["target"] for item in content],
            f"Scored row digest or identity differs: {path.name}")
    for row in rows:
        require(set(row["scores"]) == set(study.ARMS), "Incomplete paired model scores")
        for score in row["scores"].values():
            table = np.asarray(score, dtype=np.float64)
            require(table.shape == (16, 4) and np.isfinite(table).all(), "Incomplete or nonfinite layout scores")
    return result


def score(model_path, out, plan, chunks, freeze_sha):
    import torch
    import transformers

    paths, _, _ = study.validate_assets()
    require(paths == plan["assets"], "Official scorer assets changed")
    study.verify_exact(model_path / "MODEL_LOCK.json", study.MODEL_LOCK_SHA)
    require(transformers.__version__ == "4.49.0" and torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
            "This scorer uses the archived CUDA BF16 Huginn environment")
    legacy, _, stage = study.import_scorer()
    torch.backends.cuda.matmul.allow_tf32 = False
    model, tokenizer = legacy.load_model(model_path)
    runtime = {
        "device": torch.cuda.get_device_name(), "capability": list(torch.cuda.get_device_capability()),
        "dtype": str(model.dtype), "torch": torch.__version__, "cuda": torch.version.cuda,
        "transformers": transformers.__version__, "model_revision": study.MODEL_REVISION,
        "model_lock_sha256": study.MODEL_LOCK_SHA, "seed": study.BASE_SEED,
        "bos": tokenizer.bos_token_id, "eos": tokenizer.eos_token_id, "pad": tokenizer.pad_token_id,
    }
    require(runtime == plan["runtime"], "Huginn runtime differs from the same-device plan")
    controllers = {arm: study.load_controller(arm, torch, legacy, model.device) for arm in study.ARMS}
    for i, (spec, content) in enumerate(zip(plan["shards"], chunks, strict=True)):
        path = out / "shards" / f"{i:04d}.json"
        if read_shard(path, spec, content, runtime, freeze_sha) is not None:
            continue
        _, blocks = build_shard(stage, tokenizer, content, plan["config"])
        require(packing_digest(blocks, spec["base_seed"]) == spec["packing_sha256"], "Physical scoring batches changed")
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        table, receipt = score_shard(stage, legacy, model, tokenizer, content, plan["config"], controllers,
                                     spec["base_seed"])
        torch.cuda.synchronize()
        rows = [{"id": item["id"], "gold_content": item["target"],
                 "scores": {arm: [table[arm][key][j]["scores"] for key in LAYOUTS] for arm in study.ARMS}}
                for j, item in enumerate(content)]
        require(costs_match(receipt["cost"], spec), "Actual model work differs from the frozen scoring geometry")
        receipt.update(freeze_sha256=freeze_sha, rows=rows, runtime=runtime, rows_sha256=commitment(rows),
                       elapsed_seconds=time.perf_counter() - start, peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                       peak_reserved_bytes=torch.cuda.max_memory_reserved())
        study.lock_json(path, receipt)
        read_shard(path, spec, content, runtime, freeze_sha)
        print(f"{i + 1}/{len(chunks)} mechanism shards sealed", flush=True)


def analyze(out, plan, chunks, freeze_sha):
    rows, work = [], []
    for i, (spec, content) in enumerate(zip(plan["shards"], chunks, strict=True)):
        receipt = read_shard(out / "shards" / f"{i:04d}.json", spec, content, plan["runtime"], freeze_sha)
        require(receipt is not None, "All same-device scoring shards must close before analysis")
        work.append({key: receipt[key] for key in ("rows_sha256", "cost", "elapsed_seconds", "peak_allocated_bytes",
                                                  "peak_reserved_bytes")})
        rows.extend(receipt["rows"])
    subjects = [row["task"] for chunk in chunks for row in chunk]
    arms = {arm: np.asarray([row["scores"][arm] for row in rows], dtype=np.float64).reshape(-1, 4, 4, 4)
            for arm in study.ARMS}
    gold_content = np.asarray([row["gold_content"] for row in rows])[:, None, None]
    rotations = np.arange(4)
    gold_letter = (gold_content - rotations[None, :, None] + rotations[None, None, :]) % 4
    correct = {arm: values.argmax(axis=-1) == gold_letter for arm, values in arms.items()}
    contrasts = {}
    for left, right in (("native", "s1_zero_label"), ("native", "s0_human_gold"), ("s0_human_gold", "s1_zero_label")):
        effect = decompose(arms[left], arms[right])
        energy = {key: float(getattr(effect, key).mean()) for key in ("letter", "position", "content", "residual", "total")}
        report = {
            "mean_energy_nats_squared": energy, "mean_letter_profile": effect.letter_profile.mean(axis=0).tolist(),
            "mean_position_profile": effect.position_profile.mean(axis=0).tolist(),
            "energy_fraction": ({key: energy[key] / energy["total"] for key in energy if key != "total"}
                                if energy["total"] else None),
            "correct_gains_all_layouts": int((correct[right] & ~correct[left]).sum()),
            "correct_losses_all_layouts": int((correct[left] & ~correct[right]).sum()),
        }
        if (left, right) == ("native", "s1_zero_label"):
            report["primary"] = paired_primary(effect, subjects)
        contrasts[f"{right}-minus-{left}"] = report
    return {"freeze_sha256": freeze_sha, "questions": len(rows), "layouts_per_question": len(LAYOUTS),
            "correct_all_layouts": {arm: int(array.sum()) for arm, array in correct.items()},
            "correct_identity_layout": {arm: int(array[:, 0, 0].sum()) for arm, array in correct.items()},
            "contrasts": contrasts, "shard_work": work}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "score", "analyze"))
    parser.add_argument("--decision", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--reviews", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", type=Path)
    options = parser.parse_args()
    plan, chunks = prepare(options.decision, options.reference, options.reviews)
    freeze = options.out / "FACTORIAL_FREEZE.json"
    if options.phase == "prepare":
        print(study.lock_json(freeze, plan))
    else:
        require(study.read_json(freeze) == plan, "Replayed inputs and implementation differ from the pre-inference freeze")
        freeze_sha = study.sha256(freeze)
        if options.phase == "score":
            require(options.model is not None, "Specify the official local Huginn model directory")
            score(options.model, options.out, plan, chunks, freeze_sha)
        else:
            report = analyze(options.out, plan, chunks, freeze_sha)
            print(study.lock_json(options.out / "FACTORIAL_ANALYSIS.json", report))


if __name__ == "__main__":
    main()
