"""Freeze complete-question coverage for the six Huginn CUDA technical probes."""

from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
from math import ceil
from pathlib import Path

from transformers import AutoTokenizer

from . import run_six_loopcd_candidates as runner
from . import six_loopcd_core as core


SALT = 'huginn-loopcd-hellaswag-complete-probe-v1'


def batch_identity(shard, number, work, chunk, head_rows):
    seed = core.archive_seed(shard, number)
    record = runner.inputs.batch_record(shard, number, work, chunk)
    packing, layout = sha256(), sha256()
    runner.study.update_digest(packing, record)
    count, position = 0, 0
    lengths, questions = [], []
    for row, item in enumerate(work):
        for request in item.requests:
            question = chunk[request.row]
            ident, choice = question['id'], request.choice
            n = len(request.targets)
            if request.start != item.start or not 0 < n <= len(item.inp) - item.start:
                raise ValueError('A deterministic choice cannot be gathered at the archived predictor positions')
            runner.study.update_digest(layout, (ident, choice, row, position, item.start, request.targets,
                                                len(question['choices'][choice])))
            questions.append(ident)
            lengths.append(n)
            count += 1
        position += len(item.inp) - item.start
    width = max(len(item.inp) for item in work)
    return {'shard': shard, 'batch': number, 'seed': seed, 'packing_sha256': packing.hexdigest(),
            'target_layout_sha256': layout.hexdigest(), 'width': width, 'batch_size': len(work),
            'padded_input_tokens': len(work) * width, 'predictor_positions': position,
            'candidate_branches': count, 'target_tokens': sum(lengths), 'largest_branch_target_tokens': max(lengths),
            'native_head_calls': ceil(position / head_rows), 'question_ids': list(dict.fromkeys(questions))}


def hashed(key):
    return sha256(f'{SALT}/{key}'.encode()).hexdigest()


def coverage(observed):
    full = [ident for ident, choices in observed.items()
            if set(choices) == set(range(next(iter(choices.values()))[3]))]
    return {**core.complete_binding(full), 'partial_questions': len(observed) - len(full)}


def check_targets(results, options, key):
    for ident, choice, n, chars, width in options:
        if choice in results[ident]:
            raise ValueError('Target occurrence is duplicated across the exact original batches')
        results[ident][choice] = (key, n, chars, width)


def select_hellaswag(choices):
    eligible = defaultdict(list)
    for ident, options in choices.items():
        if set(options) != set(range(4)) or any(width != 4 for _, _, _, width in options.values()):
            raise ValueError('Unexpected incomplete HellaSwag question in the archive')
        locations = {value[0] for value in options.values()}
        if len(locations) == 4 and len({value[2] for value in options.values()}) > 1:
            shard, = {value[0] for value in locations}
            eligible[shard].append(ident)
    shards = sorted((shard for shard, ids in eligible.items() if len(ids) >= 2), key=hashed)[:4]
    if len(shards) != 4:
        raise ValueError('At least four archived shards must support the complete probe')
    anchors = []
    for shard in shards:
        ordered = sorted(eligible[shard], key=lambda ident: (max(row[1] for row in choices[ident].values()), hashed(ident)))
        midpoint = len(ordered) // 2
        for category, bucket in (('short', ordered[:midpoint]), ('long', ordered[midpoint:])):
            ident = min(bucket, key=hashed)
            rows = choices[ident]
            anchors.append({'id': ident, 'shard': shard, 'continuation_group': category,
                            'batches': [rows[i][0][1] for i in range(4)],
                            'target_tokens': [rows[i][1] for i in range(4)],
                            'characters': [rows[i][2] for i in range(4)]})
    return anchors


def freeze_task(task, profile, spec, stage, tokenizer):
    chunks = runner.input_chunks(task, spec, profile, stage, tokenizer)
    original = {(row['shard'], row['batch']): row for row in profile['geometry_probe_batches']}
    scan_shards = dict.fromkeys(shard for shard, _ in original)
    archive, all_touched = {}, defaultdict(dict)
    touched = {ident for row in original.values() for ident in row['question_ids']}
    for shard in scan_shards:
        chunk = chunks[shard]
        for number, work in enumerate(core.iter_batches(stage, tokenizer, chunk, spec['config'])):
            key = (shard, number)
            if key in original or task == 'hellaswag':
                archive[key] = work
            if task != 'hellaswag':
                continue
            for item in work:
                for request in item.requests:
                    question = chunk[request.row]
                    ident, choice = question['id'], request.choice
                    if ident in touched:
                        check_targets(all_touched, [(ident, choice, len(request.targets),
                                                   len(question['choices'][choice]), len(question['choices']))], key)
    anchors = select_hellaswag(all_touched) if task == 'hellaswag' else []
    selected = set(original) | {(row['shard'], batch) for row in anchors for batch in row['batches']}
    observed, descriptors = defaultdict(dict), []
    for shard, batch in sorted(selected):
        work, chunk = archive[shard, batch], chunks[shard]
        row = batch_identity(shard, batch, work, chunk, spec['config']['head_rows'])
        old = original.get((shard, batch))
        if old is not None and any(old[key] != value for key, value in row.items()):
            raise ValueError('The proposed supplement changes an original probe')
        targets, _ = core.probe_target_map(stage.pack(work, 'cpu'), chunk, row)
        check_targets(observed, targets, (shard, batch))
        descriptors.append(row)
    complete = coverage(observed)
    if complete['complete_questions'] == 0 or any(
        set(observed[row['id']]) != set(range(4)) for row in anchors
    ):
        raise ValueError('Missing complete question targets in the frozen union')
    return {**complete, 'geometry_probe_batches': descriptors, 'hellaswag_anchor_questions': anchors,
            'base_batches': len(original), 'added_batches': len(selected) - len(original)}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    profile_path = runner.ROOT / 'SIX_LOOPCD_INPUT_GEOMETRY_CPU.json'
    inventory_path = runner.PROTOCOL / 'requests/INPUTS.json'
    for path, digest in ((profile_path, runner.GEOMETRY), (inventory_path, runner.INVENTORY)):
        runner.study.verify_exact(path, digest)
    profiles, specs = (runner.study.read_json(path)['tasks'] for path in (profile_path, inventory_path))
    _, stage = runner.inputs.archive_modules()
    tokenizer = AutoTokenizer.from_pretrained(runner.study.ASSETS / 'tokenizer', local_files_only=True, trust_remote_code=True)
    results = {}
    for task in runner.TASKS:
        result = freeze_task(task, profiles[task], specs[task], stage, tokenizer)
        results[task] = result
        print(task, result['complete_questions'], result['partial_questions'], result['added_batches'], flush=True)
    plan = {'status': 'CPU_TECHNICAL_GEOMETRY_UNION_FROZEN', 'source_geometry_sha256': runner.GEOMETRY,
            'inventory_sha256': runner.INVENTORY, 'selection_salt': SALT,
            'freezer_sha256': runner.study.sha256(Path(__file__)), 'tasks': results}
    print(runner.study.lock_json(args.out, plan), flush=True)


if __name__ == '__main__':
    main()
