"""Exploratory displayed-position diagnostic on the sealed K32 MMLU scores."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


ARMS = ("native", "s0_human_gold", "s1_zero_label")
PAIRS = ((ARMS[0], ARMS[1]), (ARMS[0], ARMS[2]), (ARMS[1], ARMS[2]))
SLOTS = ["A", "B", "C", "D"]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_bound(path, expected):
    blob = path.read_bytes()
    require(sha256(blob).hexdigest() == expected, f"Digest differs: {path.name}")
    return blob


def rows(blob):
    return list(map(json.loads, blob.splitlines()))


def prediction_summary(scores, gold, base_correct):
    answer = scores.argmax(axis=1)
    correct = answer == gold
    return {
        "correct": int(correct.sum()),
        "predicted_slot_counts": np.bincount(answer, minlength=4).tolist(),
        "rescues_vs_left": int((correct & ~base_correct).sum()),
        "regressions_vs_left": int((base_correct & ~correct).sum()),
    }


def slot_diagnostic(left, right, subjects, gold):
    delta = right - left
    delta -= delta.mean(axis=1, keepdims=True)
    total = delta.sum(axis=0)
    offset = np.zeros_like(delta)
    by_subject = {}
    for subject in sorted(set(subjects)):
        mask = subjects == subject
        held_count = int(mask.sum())
        shift = (total - delta[mask].sum(axis=0)) / (len(delta) - held_count)
        offset[mask] = shift
        by_subject[str(subject)] = {"held_n": held_count, "offset": shift.tolist()}
    residual = delta - offset
    power = float(np.square(delta).sum())
    residual_power = float(np.square(residual).sum())
    baseline = left.argmax(axis=1) == gold
    held_offsets = np.asarray([row["offset"] for row in by_subject.values()])
    offset_only = left + offset
    return {
        "all_subject_centered_delta_means": delta.mean(axis=0).tolist(),
        "held_subject_offset_min": held_offsets.min(axis=0).tolist(),
        "held_subject_offset_max": held_offsets.max(axis=0).tolist(),
        "held_subject_offset_sha256": sha256(json.dumps(by_subject, sort_keys=True).encode()).hexdigest(),
        "within_question_delta_rms": float(np.sqrt(power / delta.size)),
        "remaining_delta_rms": float(np.sqrt(residual_power / delta.size)),
        "cross_fitted_fraction_squared_delta_removed": 1 - residual_power / power if power else None,
        "left_plus_offset_disagreements_with_right": int((offset_only.argmax(axis=1) != right.argmax(axis=1)).sum()),
        "left": prediction_summary(left, gold, baseline),
        "right": prediction_summary(right, gold, baseline),
        "left_plus_offset": prediction_summary(offset_only, gold, baseline),
        "right_minus_offset": prediction_summary(right - offset, gold, baseline),
    }


def audit(result_root, requests_path, signed_path, signed_sha):
    sealed = json.loads(read_bound(signed_path, signed_sha))
    freeze_sha = sealed["scoring_freeze_sha256"]
    freeze = json.loads(read_bound(result_root / "CONFIRMATION_FREEZE.json", freeze_sha))
    spec = freeze["tasks"]["mmlu"]
    input_sha = spec["input_sha256"]
    request = rows(read_bound(requests_path, input_sha))
    size = spec["n"]
    ids = [row["id"] for row in request]
    require(sealed["task"] == "mmlu" and len(ids) == len(set(ids)) == size == sealed["n"] == 14042,
            "Sealed MMLU identity population differs")
    require(all(row["task"].startswith("mmlu_") and row["id"].startswith(row["task"] + ":") for row in request),
            "Subject mapping is ambiguous")
    require(all(row["choices"] == SLOTS for row in request), "Candidate response labels differ")
    subject = np.asarray([row["task"].removeprefix("mmlu_") for row in request])
    require(len(set(subject)) == 57, "Official subject inventory differs")
    gold = np.asarray([row["target"] for row in request])
    require(np.issubdtype(gold.dtype, np.integer) and np.all((0 <= gold) & (gold < 4)),
            "Gold indices differ")
    variants = {}
    hashes = {}
    for arm in ARMS:
        expected = sealed["arm_receipts"][arm]["prediction_sha256"]
        predictions = rows(read_bound(result_root / f"mmlu__{arm}.jsonl", expected))
        raw, normalized = [], []
        require(len(predictions) == size, f"Prediction population differs for {arm}")
        for item, row in zip(request, predictions, strict=True):
            chars = [len(choice) for choice in item["choices"]]
            require((row["id"], row["gold"], row["choices"], row["chars"]) ==
                    (item["id"], item["target"], item["choices"], chars),
                    f"Candidate identity differs for {arm}")
            score = np.asarray(row["scores"], dtype=np.float64)
            require(score.shape == (4,) and np.isfinite(score).all() and min(chars) > 0, "Bad candidate scores")
            norm = score / chars
            require(row["metrics"] == {
                "acc": bool(score.argmax() == row["gold"]),
                "acc_norm": bool(norm.argmax() == row["gold"]),
            }, "Archived correctness differs")
            raw.append(score)
            normalized.append(norm)
        hashes[arm] = expected
        variants[arm] = {"acc": np.asarray(raw), "acc_norm": np.asarray(normalized)}
    return {
        "scope": "Post-hoc fixed-score analysis; offset uses no gold and excludes the held subject. No re-evaluation of the model or registered gate.",
        "n": size,
        "subjects": len(set(subject)),
        "candidate_response_labels": SLOTS,
        "gold_slot_counts": np.bincount(gold, minlength=4).tolist(),
        "source_sha256": {"analysis": signed_sha, "freeze": freeze_sha, "request": input_sha, "predictions": hashes},
        "comparisons": {
            f"{right}-minus-{left}": {
                metric: slot_diagnostic(variants[left][metric], variants[right][metric], subject, gold)
                for metric in ("acc", "acc_norm")
            }
            for left, right in PAIRS
        },
    }


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("result_root", type=Path)
    parser.add_argument("requests", type=Path)
    parser.add_argument("signed_analysis", type=Path)
    parser.add_argument("--signed-sha", required=True)
    args = parser.parse_args()
    print(json.dumps(audit(args.result_root, args.requests, args.signed_analysis, args.signed_sha),
                     indent=2, sort_keys=True, allow_nan=False))
