"""Verify the six candidate profiles using the archived tensor packer on CPU."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from math import ceil
from pathlib import Path

from profile_six_loopcd_workloads import HERE, INPUTS, PROTOCOL, STAGE, TASKS, HuginnTokenizer, extract, study


PROFILE = 'd638e3d81e76dc16d3e7f7e1faad0af7f4d0cc754664a41e52aa418db846fddc'
ARCHIVE = '989a4987a1ff513bf9810aa9ae65b4caf20b174033698f284d43b1c7de6386b1'


def verify_task(task, spec, proposal, archive, stage, token):
    request = PROTOCOL / 'requests' / f'{task}.jsonl'
    study.verify_exact(request, spec['input_sha256'])
    rows, _ = study.read_rows(request)
    conf = spec['config']
    stride = conf['shard_size']
    encoder = stage.HarnessEncoder(token, conf['max_length'])
    proposals = {(item['shard'], item['batch']): item for item in proposal['geometry_probe_batches']}
    seen, work = set(), Counter()
    for shard, offset in enumerate(range(0, len(rows), stride)):
        chunk = rows[offset:offset + stride]
        merged = stage.compact_prefixes(stage.encode_rows(chunk, encoder))
        for index, batch in enumerate(stage.batch_work(merged, conf['max_batch'], conf['token_cap'], conf['attention_cap'])):
            packed, native_branches, gather, references, counts = stage.pack(batch, 'cpu')
            width = packed[0].shape[1]
            positions = packed[1].numel()
            work.update(forward_calls=1, padded_input_tokens=packed[0].numel(), predictor_positions=positions,
                        candidate_branches=len(native_branches), target_tokens=gather[1].numel(),
                        native_head_calls=ceil(positions / conf['head_rows']))
            if len(counts) != len(native_branches) or sum(counts) != len(references) or len(references) != gather[1].numel():
                raise ValueError(f'{task}/{shard}/{index} has missing packed candidate scores')
            key = (shard, index)
            if key not in proposals:
                continue
            seen.add(key)
            chosen = proposals[key]
            target_positions = gather[0].tolist()
            target_ids = gather[1].tolist()
            item_numbers, physical_pos = packed[1].tolist(), packed[2].tolist()
            digest = sha256()
            cursor = 0
            for branch, count in enumerate(counts.tolist()):
                req = native_branches[branch]
                start = target_positions[cursor]
                row = chunk[req.row]
                if (references[cursor:cursor + count].tolist() != [branch] * count
                        or target_positions[cursor:cursor + count] != list(range(start, start + count))
                        or target_ids[cursor:cursor + count] != list(req.targets)):
                    raise ValueError('Archived tensor packer targets are not contiguous and exact for the selected geometry')
                study.update_digest(digest, (row['id'], req.choice, item_numbers[start], start, physical_pos[start],
                                             target_ids[cursor:cursor + count], len(row['choices'][req.choice])))
                cursor += count
            if (cursor, width, positions, digest.hexdigest()) != (
                chosen['target_tokens'], chosen['width'], chosen['predictor_positions'], chosen['target_layout_sha256']
            ):
                raise ValueError(f'{task}/{shard}/{index}: target layout does not replay with the actual packer')
    if len(seen) != len(proposals) or any(work[key] != amount for key, amount in proposal['counts'].items()):
        raise ValueError('Some proposals or complete-task work counters were not replayed')
    if any(work[key] != archive['packing'][key] for key in ('forward_calls', 'padded_input_tokens', 'predictor_positions')) \
            or work['native_head_calls'] != archive['packing']['head_calls']:
        raise ValueError('Complete task geometry differs from the archived Native cost receipt')
    return {'whole_task_archived_work_reproduced': True, 'geometry_probe_target_maps_replayed': len(seen), **dict(work)}


def run(output):
    profile_path = HERE / 'SIX_LOOPCD_INPUT_GEOMETRY_CPU.json'
    prior_path = HERE / 'SIX_CANDIDATE_PAIRED_ARCHIVE_CPU.json'
    inputs = PROTOCOL / 'requests/INPUTS.json'
    scorer = study.STAGE2 / 'code/stage2_score.py'
    for path, digest in ((profile_path, PROFILE), (prior_path, ARCHIVE), (inputs, INPUTS), (scorer, STAGE)):
        study.verify_exact(path, digest)
    profile, archive, inventory = (study.read_json(path)['tasks'] for path in (profile_path, prior_path, inputs))
    stage = extract(scorer, 'Request', 'Work', 'HarnessEncoder', 'encode_rows', 'compact_prefixes', 'batch_work', 'pack')
    token = HuginnTokenizer()
    results = {}
    for task in TASKS:
        results[task] = verify_task(task, inventory[task], profile[task], archive[task], stage, token)
        print(task, results[task]['forward_calls'], 'complete batches verified', flush=True)
    count = sum(row['geometry_probe_target_maps_replayed'] for row in results.values())
    if count != 48:
        raise ValueError('The six eight-batch geometry proposals did not replay')
    summary = {'status': 'CPU_ARCHIVED_TENSOR_PACKER_PARITY_ONLY', 'input_profile_sha256': PROFILE,
               'historical_archive_audit_sha256': ARCHIVE, 'physical_target_maps_verified': count,
               'complete_batches_verified': sum(row['forward_calls'] for row in results.values()),
               'tasks': results, 'gpu_runtime_or_new_scores_verified': False}
    print(study.lock_json(output, summary), flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=HERE / 'SIX_LOOPCD_TENSOR_PACKER_CPU.json')
    run(parser.parse_args().output)
