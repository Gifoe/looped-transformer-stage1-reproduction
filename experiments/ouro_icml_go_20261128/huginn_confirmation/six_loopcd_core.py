"""Shared-recurrence scoring and exact multi-token checks for six Huginn tasks."""

from collections import Counter
from hashlib import sha256
from math import fsum, isfinite

import torch

from . import loopcd_bf16_canary as tech
from . import loopcd_candidate as adapter
from . import run_huginn_confirmation as study


def iter_batches(stage, tokenizer, requests, config):
    encoder = stage.HarnessEncoder(tokenizer, config['max_length'])
    work = stage.compact_prefixes(stage.encode_rows(requests, encoder))
    return stage.batch_work(work, config['max_batch'], config['token_cap'], config['attention_cap'])


def archive_seed(shard, batch):
    return study.BASE_SEED + 10000 * shard + batch


def score_shard(stage, candidate_row, model, tokenizer, requests, config, shard):
    output, totals = stage.render(requests), Counter()
    for number, batch in enumerate(iter_batches(stage, tokenizer, requests, config)):
        packed, refs, gather, token_refs, counts = stage.pack(batch, model.device)
        branches = adapter.paired_states(model, packed, archive_seed(shard, number))
        scores = adapter.score_packed(model, branches, config['head_rows'], gather, token_refs, counts, totals)
        stage.record(output, refs, scores.option_tables)
        padded = packed[0].numel()
        totals.update(forward_calls=1, padded_input_tokens=padded, dense_loop_token_calls=study.DEPTH * padded,
                      reference_coda_passes=1, reference_coda_block_calls=2, reference_coda_padded_tokens=padded)
    return {arm: [candidate_row(row, arm) for row in output] for arm in adapter.ARMS}, dict(totals)


def probe_target_map(pack, requests, selected):
    packed, refs, gather, token_refs, counts = pack
    query, targets = [vector.cpu().tolist() for vector in gather]
    positions, within = packed[1].cpu().tolist(), packed[2].cpu().tolist()
    binding, cursor, options, tokens = sha256(), 0, [], []
    for branch, count in enumerate(counts.tolist()):
        request = refs[branch]
        row = requests[request.row]
        start = query[cursor]
        identity = row['id']
        chars = len(row['choices'][request.choice])
        chunk = targets[cursor:cursor + count]
        if (count <= 0 or chars <= 0 or chunk != list(request.targets)
                or query[cursor:cursor + count] != list(range(start, start + count))
                or token_refs[cursor:cursor + count].tolist() != [branch] * count):
            raise ValueError('Invalid branch target map')
        study.update_digest(binding, (identity, request.choice, positions[start], start, within[start], chunk, chars))
        options.append((identity, request.choice, count, chars, len(row['choices'])))
        tokens.extend([identity] * count)
        cursor += count
    if (cursor, len(options), packed[0].numel(), len(positions), binding.hexdigest()) != (
        selected['target_tokens'], selected['candidate_branches'], selected['padded_input_tokens'],
        selected['predictor_positions'], selected['target_layout_sha256']
    ):
        raise ValueError('Physical target bindings differ from the sealed six-task geometry')
    return options, tokens


def fp64_guidance(head, gather, positions, audit, ids):
    """Stream one vocabulary chunk at a time, keeping the full FP64 normalization."""
    queries, targets = [vector.cpu() for vector in gather]
    oracle = {arm: torch.full((targets.numel(),), float('nan'), dtype=torch.float64)
              for arm in (adapter.FIXED, adapter.ADAPTIVE)}
    start = 0
    for raw, ref in zip(head[::2], head[1::2], strict=True):
        stop = start + len(raw)
        chosen = (queries >= start) & (queries < stop)
        index, tokens = queries[chosen] - start, targets[chosen]
        final, first = raw.cpu().double(), ref.cpu().double()
        audit.batch('finite_full_vocab', bool(torch.isfinite(final).all() and torch.isfinite(first).all()), ids)
        top = final.softmax(-1).topk(2, dim=-1).values
        dose = 0.5 * (1 - (top[:, :1] - top[:, 1:]))
        actual = adapter.adaptive_strength(raw.float()).cpu().double()
        maximum = float((dose - actual).abs().max())
        audit.observe('adaptive_strength_absolute', [maximum])
        audit.batch('adaptive_strength_absolute', maximum <= tech.STRENGTH_ATOL
                    and bool(((0 <= actual) & (actual <= 0.5)).all()), ids)
        for arm, reference in ((adapter.FIXED, 0.5), (adapter.ADAPTIVE, dose)):
            adjusted = final + reference * (final - first)
            oracle[arm][chosen] = adjusted.log_softmax(-1)[index, tokens]
        start = stop
    if start != positions or any(not torch.isfinite(values).all() for values in oracle.values()):
        raise ValueError('FP64 oracle did not cover all scored positions')
    return {arm: scores.tolist() for arm, scores in oracle.items()}


def complete_binding(identities):
    digest = sha256()
    ordered = sorted(identities)
    if len(ordered) != len(set(ordered)):
        raise ValueError('Complete question identities must be distinct')
    study.update_digest(digest, ordered)
    return {'complete_questions': len(ordered), 'complete_question_ids_sha256': digest.hexdigest()}


def compare_rows(audit, slots):
    complete = []
    for name, options in slots.items():
        if not options:
            continue
        exemplar = next(iter(options.values()))
        width = exemplar[1]
        if any(row[1] != width for row in options.values()) or not set(options) <= set(range(width)):
            raise ValueError('Invalid option index or inconsistent question width')
        if set(options) != set(range(width)):
            continue
        ordered = [options[i] for i in range(width)]
        chars = [row[0] for row in ordered]
        for arm in adapter.ARMS:
            current = [row[2][arm] for row in ordered]
            expected = [row[3][arm] for row in ordered]
            agree = (tech.argmax(current) == tech.argmax(expected) and
                     tech.argmax(tech.normalize(current, chars)) == tech.argmax(tech.normalize(expected, chars)))
            audit.check(f'{arm}_both_complete_question_argmax', [agree], [name])
        complete.append(name)
    return complete_binding(complete)


def probe(stage, legacy, model, batch, requests, config, identity, audit, slots):
    pack = stage.pack(batch, model.device)
    packed, _, gather, token_refs, counts = pack
    options, token_ids = probe_target_map(pack, requests, identity)
    ids, seed, head_rows = identity['question_ids'], identity['seed'], config['head_rows']

    def run_adapter():
        branches = adapter.paired_states(model, packed, seed, capture_raw=True)
        scored, heads = tech.captured_outputs(model, lambda: adapter.score_packed(
            model, branches, head_rows, gather, token_refs, counts, Counter(), audit_tokens=True))
        return branches, scored, heads

    current, scored, head = run_adapter()
    replay, replay_scores, replay_head = run_adapter()
    native, raw_native = tech.archive_state(legacy.forward, model, packed, study.DEPTH, seed)
    first, raw_first = tech.archive_state(legacy.forward, model, packed, 1, seed)
    original, historic_head = tech.archived_head(stage, model, native, study.DEPTH, head_rows, gather, token_refs, counts)
    _, first_head = tech.archived_head(stage, model, first, 1, head_rows, gather, token_refs, counts)
    for label, a, b in (('native_hidden_exact', current.final, native), ('first_hidden_exact', current.first, first),
                       ('native_latent_exact', current.raw_latents[1], raw_native), ('first_latent_exact', current.raw_latents[0], raw_first),
                       ('native_repeat_hidden_exact', current.final, replay.final), ('first_repeat_hidden_exact', current.first, replay.first)):
        audit.batch(label, tech.equal_bits(a, b), ids)
    for label, left, right in (('native_head_exact', head[::2], historic_head), ('first_head_exact', head[1::2], first_head),
                               ('repeat_heads_exact', head, replay_head)):
        audit.batch(label, len(left) == len(right) and all(tech.equal_bits(a, b) for a, b in zip(left, right)), ids)
    audit.batch('native_zero_strength_exact', all(tech.equal_bits(adapter.extrapolate(raw.float(), ref.float(), 0), raw.float())
                and tech.equal_bits(adapter.extrapolate(raw.float(), raw.float(), 0.5), raw.float())
                and tech.equal_bits(adapter.extrapolate(raw.float(), raw.float(), adapter.adaptive_strength(raw.float())), raw.float())
                for raw, ref in zip(head[::2], head[1::2], strict=True)), ids)
    audit.batch('receiver_and_projection_dtype', model.dtype == current.final.dtype
                and all(item.dtype == model.dtype for item in [current.first, *head]), ids)
    exact = tech.gathered_native(historic_head, gather)
    for arm in adapter.ARMS:
        archive = exact if arm == adapter.NATIVE else scored.token_logp[arm]
        audit.check(f'{arm}_token_exact_local_repeat', (a == b == c for a, b, c in zip(
            scored.token_logp[arm], replay_scores.token_logp[arm], archive, strict=True)), token_ids)
    raw_now = scored.option_tables[adapter.NATIVE]
    audit.check('native_option_and_greedy_exact', (a == b and c == d for a, b, c, d in zip(
        raw_now[0], original[0], raw_now[1], original[1], strict=True)), [row[0] for row in options])
    oracle = fp64_guidance(head, gather, current.final.shape[0], audit, ids)
    for arm in oracle:
        differences = [abs(a - b) for a, b in zip(scored.token_logp[arm], oracle[arm], strict=True)]
        audit.error(f'{arm}_token_nats', differences, [tech.TOKEN_ATOL] * len(token_ids), token_ids)
    cursor = 0
    for branch, (key, choice, count, chars, width) in enumerate(options):
        if choice in slots[key]:
            raise ValueError('An option occurred twice in the frozen probe union')
        measured = {arm: scored.option_tables[arm][0][branch] for arm in adapter.ARMS}
        expected = {arm: fsum(scores[cursor:cursor + count]) for arm, scores in oracle.items()}
        expected[adapter.NATIVE] = original[0][branch]
        for arm, reference in expected.items():
            allowed = 0 if arm == adapter.NATIVE else tech.TOKEN_ATOL * count
            difference = abs(measured[arm] - reference)
            audit.error(f'{arm}_raw_option_nats', [difference], [allowed], [key])
            audit.error(f'{arm}_normalized_option_nats', [difference / chars], [allowed / chars], [key])
        slots[key][choice] = (chars, width, measured, expected)
        cursor += count


def validate_rows(predictions, requests):
    if set(predictions) != set(adapter.ARMS):
        raise ValueError('Missing a paired scoring arm')
    for values in predictions.values():
        for row, expected in zip(values, requests, strict=True):
            choices, gold = expected['choices'], expected['target']
            chars, scores = row['chars'], row['scores']
            if ((row['id'], row['choices'], row['gold'], chars) != (expected['id'], choices, gold, list(map(len, choices)))
                    or len(scores) != len(chars) or any(size < 1 for size in chars)
                    or not all(type(score) in (int, float) and isfinite(score) for score in scores)):
                raise ValueError('Invalid official candidate result')
            checks = {'acc': tech.argmax(scores) == gold, 'acc_norm': tech.argmax(tech.normalize(scores, chars)) == gold}
            if row['metrics'] != checks or any(type(flag) is not bool for flag in row['metrics'].values()):
                raise ValueError('Candidate decision does not agree with its scores')
