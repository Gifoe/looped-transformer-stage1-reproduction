"""Score Ouro K4 Native and both LoopCD-Logits variants on one archived candidate trunk."""

from collections import Counter
from math import isfinite

import torch


DEPTH = 4
ARMS = ("native", "fixed", "adaptive")
STAGE_TAGS = {"native": "native_k4", "fixed": "loopcd_fixed_k4", "adaptive": "loopcd_adaptive_k4"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def work_batches(stage, tokenizer, rows, config):
    encoder = stage.HarnessEncoder(tokenizer, config["max_length"])
    work = stage.compact_prefixes(stage.encode_rows(rows, encoder))
    return stage.batch_work(work, config["max_batch"], config["token_cap"], config["attention_cap"])


def candidate(row, arm):
    scores = row["scores"][arm]
    lengths = row["denominators"]
    gold = row["gold"]
    require(len(scores) == len(lengths) == len(row["choices"]) and
            all(isfinite(score) for score in scores) and all(n > 0 for n in lengths), "Invalid option table")
    raw = max(range(len(scores)), key=scores.__getitem__)
    norm = max(range(len(scores)), key=lambda j: scores[j] / lengths[j])
    return {"id": row["id"], "gold": gold, "choices": row["choices"], "chars": lengths, "scores": scores,
            "metrics": {"acc": raw == gold, "acc_norm": norm == gold}}


@torch.inference_mode()
def score_shard(stage, model, tokenizer, rows, config, device):
    require(bool(rows) and all(row["benchmark"] in ("sciq", "piqa") for row in rows),
            "This scorer is scoped to the two archived candidate gaps")
    rendered = stage.render(rows)
    cost = Counter()
    for batch in work_batches(stage, tokenizer, rows, config):
        packed, references, gather, tokens, counts = stage.pack(batch, device)
        hidden, _ = stage.native_trunk(model, packed, (DEPTH,), shared=False)
        tables = stage.score_head(model, hidden, (DEPTH,), config["head_rows"], gather, tokens, counts, cost, apple=True)
        stage.record(rendered, references, {arm: tables[tag] for arm, tag in STAGE_TAGS.items()})
        padded = packed[0].numel()
        cost.update(forward_calls=1, padded_input_tokens=padded,
                    dense_loop_token_calls=DEPTH * padded, predictor_positions=packed[1].numel(),
                    candidate_branches=len(references), target_tokens=gather[0].numel())
    result = {arm: [candidate(row, arm) for row in rendered] for arm in ARMS}
    for arm, predictions in result.items():
        observed = [(row["id"], row["gold"], row["choices"]) for row in predictions]
        expected = [(row["id"], row["target"], row["choices"]) for row in rows]
        require(observed == expected, f"Changed candidate request identities for {arm}")
    return result, dict(cost)


def parity(fresh_native, archive_native):
    """Check cross-runtime reuse on all option scores and preserve the raw diagnosis."""
    require(len(fresh_native) == len(archive_native) and bool(fresh_native), "Native parity requires a complete paired task")
    changed_scores = changed_questions = raw_switch = norm_switch = 0
    max_difference = 0.0
    for fresh, old in zip(fresh_native, archive_native, strict=True):
        fields = ("id", "gold", "choices", "chars")
        require(all(fresh[key] == old[key] for key in fields), "Archived Native identity or lengths differ")
        diff = [abs(x - y) for x, y in zip(fresh["scores"], old["scores"], strict=True)]
        max_difference = max(max_difference, *diff)
        changed_scores += sum(delta != 0 for delta in diff)
        changed_questions += any(delta != 0 for delta in diff)
        left, right = fresh["scores"], old["scores"]
        labels = range(len(left))
        raw_switch += max(labels, key=left.__getitem__) != max(labels, key=right.__getitem__)
        norm_switch += max(labels, key=lambda j: left[j] / fresh["chars"][j]) != max(
            labels, key=lambda j: right[j] / old["chars"][j])
    return {"full_option_score_parity": changed_scores == 0, "questions": len(fresh_native),
            "changed_option_scores": changed_scores, "changed_questions": changed_questions,
            "raw_prediction_disagreements": raw_switch, "normalized_prediction_disagreements": norm_switch,
            "max_absolute_option_score_difference": max_difference}
