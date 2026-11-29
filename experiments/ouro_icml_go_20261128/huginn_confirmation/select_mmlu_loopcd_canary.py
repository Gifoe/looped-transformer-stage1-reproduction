"""Seal complete original MMLU batches by geometry, without model scores."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path

from recover_candidate_stage2 import HERE, PROTOCOL, HuginnTokenizer, extract, study


DECISION = HERE.parent / "paper/HUGINN_LOOPCD_CANDIDATE_DECISION.md"
DECISION_SHA256 = "d66c3c062db5f6f443142a982390b82ca2c77a0606f3c5e0a95a33cac4e6c662"
SALT = "huginn-loopcd-mmlu-native-batch-canary-v1"
COUNT = 8


def derive():
    binding = study.read_json(PROTOCOL / "requests/INPUTS.json")["tasks"]["mmlu"]
    requests = study.STAGE2 / "inputs/mmlu.jsonl"
    study.verify_exact(requests, binding["input_sha256"])
    rows, _ = study.read_rows(requests)
    stage = extract(study.STAGE2 / "code/stage2_score.py",
                    "Request", "Work", "HarnessEncoder", "encode_rows", "compact_prefixes", "batch_work")
    config = binding["config"]
    encoder = stage.HarnessEncoder(HuginnTokenizer(), config["max_length"])
    stride = config["shard_size"]
    packing = sha256()
    population = []
    for shard, offset in enumerate(range(0, len(rows), stride)):
        chunk = rows[offset:offset + stride]
        requests = stage.encode_rows(chunk, encoder)
        compact = stage.compact_prefixes(requests)
        batches = stage.batch_work(compact, config["max_batch"], config["token_cap"], config["attention_cap"])
        for batch_index, batch in enumerate(batches):
            seed = study.BASE_SEED + 10000 * shard + batch_index
            record = {
                "batch": batch_index, "seed": seed,
                "items": [{
                    "tokens_before_right_padding": part.inp, "first_predictor": part.start,
                    "requests": [(chunk[req.row]["id"], req.choice, req.targets) for req in part.requests],
                } for part in batch],
            }
            study.update_digest(packing, record)
            identity = sha256()
            study.update_digest(identity, record)
            width = max(len(part.inp) for part in batch)
            positions = sum(len(part.inp) - part.start for part in batch)
            population.append({
                "shard": shard, "batch": batch_index, "seed": seed, "width": width, "batch_size": len(batch),
                "padded_tokens": width * len(batch), "predictor_positions": positions,
                "packing_sha256": identity.hexdigest(),
                "question_ids": list(dict.fromkeys(chunk[req.row]["id"] for part in batch for req in part.requests)),
            })
    if (packing.hexdigest() != binding["packing_sha256"] or
            len(population) != binding["packing_cost"]["forward_calls"] or
            sum(batch["padded_tokens"] for batch in population) != binding["packing_cost"]["padded_input_tokens"]):
        raise ValueError("Canary must be drawn from the original full-study packing")
    return population, binding


def pick(population):
    chosen, seen = [], set()
    orders = (
        ("first", lambda x: (x["shard"], x["batch"])),
        ("last", lambda x: (-x["shard"], -x["batch"])),
        ("shortest_width", lambda x: (x["width"],)),
        ("longest_width", lambda x: (-x["width"],)),
        ("largest_padded_tokens", lambda x: (-x["padded_tokens"],)),
        ("smallest_batch_size", lambda x: (x["batch_size"],)),
    )

    def tie(x):
        return sha256(f"{SALT}\0{x['shard']}\0{x['batch']}".encode()).digest()

    def accept(reason, key):
        sample = min((x for x in population if (x["shard"], x["batch"]) not in seen), key=key)
        seen.add((sample["shard"], sample["batch"]))
        chosen.append({"selection_reason": reason, **sample})

    for label, order in orders:
        accept(label, lambda x: (*order(x), tie(x)))
    while len(chosen) < COUNT:
        accept("hash_fill", tie)
    return chosen


def run(out):
    study.verify_exact(DECISION, DECISION_SHA256)
    primary = study.read_json(HERE / "PRESPECIFIED_MMLU.WESTE.json")
    population, binding = derive()
    chosen = pick(population)
    study.lock_json(out, {
        "status": "CPU_CANARY_INPUT_SELECTION_ONLY",
        "score_access_used_for_selection": False,
        "decision_sha256": DECISION_SHA256,
        "scoring_freeze_sha256": primary["scoring_freeze_sha256"],
        "native_prediction_sha256": primary["arm_receipts"]["native"]["prediction_sha256"],
        "full_packing_sha256": binding["packing_sha256"],
        "candidate_inputs_sha256": binding["input_sha256"],
        "selected": chosen,
        "selection_salt": SALT,
        "full_batch_rows": len(population),
    })
    print(len(chosen), sum(len(x["question_ids"]) for x in chosen), study.sha256(out))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
