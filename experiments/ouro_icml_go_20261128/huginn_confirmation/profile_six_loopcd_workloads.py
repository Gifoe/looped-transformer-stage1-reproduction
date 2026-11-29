"""Reconstruct six archived Huginn workloads without loading a model or reading outcomes."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from math import ceil
from pathlib import Path

from recover_candidate_stage2 import HERE, PROTOCOL, HuginnTokenizer, extract, study


TASKS = ('arc_challenge', 'arc_easy', 'sciq', 'hellaswag', 'winogrande', 'piqa')
INPUTS = '28d4ac8c60c6caf0e72c588084137c7624ab5fade2d58cb4ffcb8c1d5738f133'
STAGE = 'e9768f49fca4f81fbbc59790ed5f222e2487adb91166349ce663da2e738ea1d1'
SALT = 'huginn-loopcd-six-input-geometry-v1'


def observe_batch(chunk, batch, index, seed, head_rows):
    layout, seen, target_lengths = sha256(), [], []
    digest = sha256()
    width = max(len(item.inp) for item in batch)
    positions = 0
    for row_number, item in enumerate(batch):
        for request in item.requests:
            original = chunk[request.row]
            ident = original['id']
            count = len(request.targets)
            if request.start != item.start or not 0 < count <= len(item.inp) - item.start:
                raise ValueError(f'Packed request for {ident} no longer has causal support')
            study.update_digest(layout, (ident, request.choice, row_number, positions, item.start,
                                         request.targets, len(original['choices'][request.choice])))
            seen.append((ident, request.choice))
            target_lengths.append(count)
        positions += len(item.inp) - item.start
    packing = {'batch': index, 'seed': seed, 'items': [{
        'tokens_before_right_padding': item.inp, 'first_predictor': item.start,
        'requests': [(chunk[request.row]['id'], request.choice, request.targets) for request in item.requests],
    } for item in batch]}
    study.update_digest(digest, packing)
    return packing, seen, {'batch': index, 'seed': seed, 'packing_sha256': digest.hexdigest(),
                           'target_layout_sha256': layout.hexdigest(), 'width': width, 'batch_size': len(batch),
                           'padded_input_tokens': width * len(batch), 'predictor_positions': positions,
                           'candidate_branches': len(seen), 'target_tokens': sum(target_lengths),
                           'largest_branch_target_tokens': max(target_lengths),
                           'native_head_calls': ceil(positions / head_rows),
                           'question_ids': list(dict.fromkeys(ident for ident, _ in seen))}


def profile_task(task, spec, stage, tokenizer):
    request_path = PROTOCOL / 'requests' / f'{task}.jsonl'
    study.verify_exact(request_path, spec['input_sha256'])
    manifest_path = PROTOCOL / 'inputs' / f'{task}.jsonl.manifest.json'
    stage_lock_path = PROTOCOL / 'scores' / task / 'LOCK.json'
    study.verify_exact(manifest_path, spec['manifest_sha256'])
    study.verify_exact(stage_lock_path, spec['source_lock_sha256'])
    rows, _ = study.read_rows(request_path)
    config = spec['config']
    encoder = stage.HarnessEncoder(tokenizer, config['max_length'])
    stride = config['shard_size']
    packing = sha256()
    batches, shards = [], []
    counters = ('padded_input_tokens', 'predictor_positions', 'candidate_branches', 'target_tokens', 'native_head_calls')
    for shard, offset in enumerate(range(0, len(rows), stride)):
        chunk = rows[offset:offset + stride]
        if any(row['benchmark'] != task for row in chunk):
            raise ValueError('Wrong task in archived request')
        seen, start = [], len(batches)
        work = stage.compact_prefixes(stage.encode_rows(chunk, encoder))
        for index, batch in enumerate(stage.batch_work(work, config['max_batch'], config['token_cap'], config['attention_cap'])):
            seed = study.BASE_SEED + 10000 * shard + index
            record, identities, profile = observe_batch(chunk, batch, index, seed, config['head_rows'])
            study.update_digest(packing, record)
            seen.extend(identities)
            batches.append({'shard': shard, **profile})
        desired = [(row['id'], index) for row in chunk for index in range(len(row['choices']))]
        if Counter(seen) != Counter(desired) or len(set(wanted[0] for wanted in desired)) != len(chunk):
            raise ValueError(f'{task}/{shard}: each frozen candidate choice must occur exactly once')
        local = batches[start:]
        shards.append({'shard': shard, 'questions': len(chunk), 'forward_calls': len(local),
                       **{key: sum(item[key] for item in local) for key in counters}})
    totals = {key: sum(item[key] for item in batches) for key in counters}
    if (len(rows), len(shards), len(batches), packing.hexdigest(), totals['padded_input_tokens'], totals['candidate_branches']) != (
        spec['n'], spec['shards'], spec['packing_cost']['forward_calls'], spec['packing_sha256'],
        spec['packing_cost']['padded_input_tokens'], spec['branches']
    ):
        raise ValueError(f'{task}: regenerated all-row packing disagrees with existing receipts')
    heads, forward, tokens = totals['native_head_calls'], len(batches), totals['padded_input_tokens']
    cost = {'forward_calls': forward, 'padded_input_tokens': tokens, 'dense_loop_token_calls': study.DEPTH * tokens,
            'native_head_calls': heads, 'reference_head_calls': heads, 'head_calls': 2 * heads,
            'reference_coda_passes': forward, 'reference_coda_block_calls': 2 * forward,
            'reference_coda_padded_tokens': tokens, 'vocabulary_normalizations': 3 * heads}
    return {'questions': len(rows), 'primary_metric': spec['primary_metric'], 'input_sha256': spec['input_sha256'],
            'packing_sha256': packing.hexdigest(), 'counts': totals, 'planned_joint_cost': cost,
            'batch_shards': shards, 'high_water': {key: max(row[key] for row in batches) for key in (
                'width', 'batch_size', 'padded_input_tokens', 'predictor_positions', 'largest_branch_target_tokens', 'native_head_calls')},
            'geometry_probe_batches': choose_probes(task, batches)}


def choose_probes(task, batches):
    order = (('first', lambda r: (r['shard'], r['batch'])), ('last', lambda r: (-r['shard'], -r['batch'])),
             ('shortest_width', lambda r: (r['width'],)), ('longest_width', lambda r: (-r['width'],)),
             ('most_padded_tokens', lambda r: (-r['padded_input_tokens'],)),
             ('most_predictor_positions', lambda r: (-r['predictor_positions'],)),
             ('deepest_continuation', lambda r: (-r['largest_branch_target_tokens'],)), ('hash_fill', lambda r: ()))

    def tie(row):
        return sha256(f"{SALT}\0{task}\0{row['shard']}\0{row['batch']}".encode()).digest()

    selected, excluded = [], set()
    for reason, key in order:
        row = min((row for row in batches if (row['shard'], row['batch']) not in excluded),
                  key=lambda row: (*key(row), tie(row)))
        excluded.add((row['shard'], row['batch']))
        selected.append({'selection_reason': reason, **row})
    return selected


def run(output):
    pinned = PROTOCOL / 'requests/INPUTS.json'
    scorer = study.STAGE2 / 'code/stage2_score.py'
    study.verify_exact(pinned, INPUTS)
    study.verify_exact(scorer, STAGE)
    combined = study.read_json(pinned)
    stage = extract(scorer, 'Request', 'Work', 'HarnessEncoder', 'encode_rows', 'compact_prefixes', 'batch_work')
    token = HuginnTokenizer()
    profiles = {}
    for task in TASKS:
        profiles[task] = profile_task(task, combined['tasks'][task], stage, token)
        print(task, profiles[task]['questions'], profiles[task]['planned_joint_cost']['forward_calls'], flush=True)
    if sum(p['questions'] for p in profiles.values()) != 17695:
        raise ValueError('Expected exactly 17,695 additions across the six remaining candidate tasks')
    cost = {key: sum(task['planned_joint_cost'][key] for task in profiles.values())
            for key in profiles[TASKS[0]]['planned_joint_cost']}
    receipt = {'status': 'CPU_INPUT_GEOMETRY_AND_COST_ONLY', 'depth': study.DEPTH,
               'bound_input_receipt_sha256': INPUTS, 'archived_stage2_sha256': STAGE,
               'runner_sha256': study.sha256(Path(__file__)), 'geometry_selection_salt': SALT,
               'full_mmlu_contract_changed': False, 'new_gpu_scores_or_runtime_claim': False,
               'questions_total': 17695, 'planned_joint_cost': cost, 'tasks': profiles}
    print(study.lock_json(output, receipt), flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=HERE / 'SIX_LOOPCD_INPUT_GEOMETRY_CPU.json')
    run(parser.parse_args().output)
