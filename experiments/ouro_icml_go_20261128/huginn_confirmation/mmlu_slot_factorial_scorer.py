"""Score crossed MMLU layouts with the archived Huginn path on common RNG blocks."""

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from unittest.mock import patch

import torch

from mmlu_slot_factorial import LETTERS, SLOTS, digest_line, render, require, unpack


@dataclass(frozen=True)
class WorkBlock:
    index: int
    layouts: dict


def variant(rows, questions, content_rotation, label_rotation):
    changed = []
    for row, q in zip(rows, questions, strict=True):
        context, assignments = render(q, content_rotation, label_rotation)
        gold = next(label for _, content, label in assignments if content == q.gold_content)
        requests = [dict(idx=i, type="loglikelihood", args=[context, f" {letter}"])
                    for i, letter in enumerate(LETTERS)]
        changed.append(dict(row, target=gold, requests=requests))
    return changed


def build_shard(stage, tokenizer, rows, config):
    """Preserve each original physical row, width and seed slot for every layout."""
    questions = [unpack(row) for row in rows]
    encoder = stage.HarnessEncoder(tokenizer, config["max_length"])
    layouts = {(c, a): variant(rows, questions, c, a) for c in SLOTS for a in SLOTS}
    require(layouts[0, 0] == rows, "Identity layout does not match the archived requests")
    original = stage.compact_prefixes(stage.encode_rows(rows, encoder))
    batches = list(stage.batch_work(original, config["max_batch"], config["token_cap"], config["attention_cap"]))
    blocks = [WorkBlock(index, {(0, 0): batch}) for index, batch in enumerate(batches)]
    wanted = {(row, label) for row in range(len(rows)) for label in SLOTS}
    positions = Counter((request.row, request.choice) for work in original for request in work.requests)
    require(positions == Counter(wanted), "Each archived scoring request must have one physical predictor")
    token_by_label = {}
    for item in original:
        for request in item.requests:
            require(request.inp == item.inp and request.start == item.start == len(item.inp) - 1 and
                    len(request.targets) == 1 and not request.dropped and not request.retokenized_boundary,
                    "Archived candidate is outside the signed one-token scoring path")
            expected = token_by_label.setdefault(request.choice, request.targets)
            require(request.targets == expected, "Archived continuation tokens depend on the prompt")
    require(len(set(token_by_label.values())) == len(LETTERS), "The four response tokens must be distinct")
    for key, source in layouts.items():
        if key == (0, 0):
            continue
        encoded = {(req.row, req.choice): req for req in stage.encode_rows(source, encoder)}
        require(encoded.keys() == wanted, "A transformed layout has incomplete requests")
        for block in blocks:
            batch = []
            for item in block.layouts[0, 0]:
                requests = [encoded[req.row, req.choice] for req in item.requests]
                candidate = requests[0]
                require(len(candidate.inp) == len(item.inp) and candidate.start == item.start and
                        all(req.inp == candidate.inp and req.start == item.start and req.targets == token_by_label[req.choice]
                            and not req.dropped and not req.retokenized_boundary for req in requests),
                        "Crossed layout changes the archived physical row or predictor geometry")
                batch.append(stage.Work(candidate.inp, item.start, requests))
            block.layouts[key] = batch
    return layouts, blocks


def packing_digest(blocks, seed):
    digest = sha256()
    for block in blocks:
        for key, work in sorted(block.layouts.items()):
            digest.update(digest_line([block.index, seed + block.index, key, [
                [item.inp, item.start, [[req.row, req.choice, req.targets] for req in item.requests]]
                for item in work
            ]]))
    return digest.hexdigest()


class InitialState:
    def __init__(self, model):
        self.function = model.initialize_state
        self.reference = None
        self.calls = 0

    def draw(self, *args, **kwargs):
        state = self.function(*args, **kwargs)
        self.calls += 1
        if self.reference is None:
            self.reference = state.detach().clone()
        elif (state.dtype != self.reference.dtype or state.device != self.reference.device or
              not torch.equal(state, self.reference)):
            raise RuntimeError("Common initial latent draw differs across arms or layouts")
        return state


@torch.inference_mode()
def score_shard(stage, legacy, model, tokenizer, rows, config, controllers, seed):
    """Return predictions only after all same-device identity and latent controls pass."""
    layouts, blocks = build_shard(stage, tokenizer, rows, config)
    expected_arms = ("native", "s0_human_gold", "s1_zero_label")
    require(tuple(controllers) == expected_arms and controllers["native"] is None and
            all(controllers[arm] is not None for arm in expected_arms[1:]), "Unexpected registered checkpoint arms")
    output = {arm: {key: stage.render(source) for key, source in layouts.items()} for arm in controllers}
    cost = {arm: Counter() for arm in controllers}
    for block in blocks:
        state_check = InitialState(model)
        with patch.object(model, "initialize_state", state_check.draw):
            for arm, controller in controllers.items():
                for key, work in block.layouts.items():
                    packed, refs, gather, token_refs, counts = stage.pack(work, model.device)
                    predictors = packed[1], packed[2]
                    before = state_check.calls
                    hidden = legacy.forward(model, packed[0], predictors, None, legacy.DEPTH,
                                            seed + block.index, controller)
                    if state_check.calls != before + 1:
                        raise RuntimeError("Archived inference did not draw exactly one recurrent initial state")
                    score = stage.score_head(model, [hidden], (legacy.DEPTH,), config["head_rows"], gather,
                                             token_refs, counts, cost[arm], apple=False)["minimal"]
                    if key == (0, 0):
                        repeated = legacy.forward(model, packed[0], predictors, None, legacy.DEPTH,
                                                  seed + block.index, controller)
                        if state_check.calls != before + 2 or not torch.equal(hidden, repeated):
                            raise RuntimeError("Repeated identity forward differs")
                    stage.record(output[arm][key], refs, {legacy.SCORE: score})
                    cost[arm].update(layout_forwards=1, padded_input_tokens=packed[0].numel())
                    if key == (0, 0):
                        cost[arm].update(identity_repeat_forwards=1, identity_repeat_tokens=packed[0].numel())
    result = {arm: {key: [legacy.candidate_row(row, legacy.SCORE) for row in scores]
                    for key, scores in predictions.items()} for arm, predictions in output.items()}
    for arm, controller in controllers.items():
        archived, work = legacy.candidate_shard(stage, model, tokenizer, rows, config, controller, seed)
        if result[arm][0, 0] != archived:
            raise RuntimeError(f"Same-device archived identity scorer disagrees for {arm}")
        cost[arm].update(identity_reference_forwards=work["forward_calls"],
                         identity_reference_tokens=work["padded_input_tokens"])
    return result, {"packing_sha256": packing_digest(blocks, seed), "base_seed": seed,
                    "identical_latent_states_and_identity_scores": True,
                    "cost": {arm: dict(totals) for arm, totals in cost.items()}}
