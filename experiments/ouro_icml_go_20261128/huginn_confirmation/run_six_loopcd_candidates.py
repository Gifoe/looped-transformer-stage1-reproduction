"""Run a prespecified, fresh three-arm Huginn candidate comparison on one device."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
from math import isfinite
from pathlib import Path
from time import perf_counter

import torch

from . import audit_mmlu_loopcd_full as frozen
from . import loopcd_bf16_canary as technical
from . import loopcd_canary_inputs as inputs
from . import loopcd_candidate as adapter
from . import run_huginn_confirmation as study
from . import run_mmlu_loopcd_full as storage
from . import six_loopcd_core as core


ROOT = Path(__file__).resolve().parent
PROTOCOL = ROOT / 'candidate_stage2_protocol'
TASKS = ('arc_challenge', 'arc_easy', 'sciq', 'winogrande', 'piqa', 'hellaswag')
REVIEW = '0556018938110cb16648db528680ae038fda83a7a31985867517288f9c0bc999'
GEOMETRY = 'd638e3d81e76dc16d3e7f7e1faad0af7f4d0cc754664a41e52aa418db846fddc'
PACKING = 'bb767f29472ce6df10c65cb7a7fae1f3967aee987ef5708dc327b9235ca3e093'
INVENTORY = '28d4ac8c60c6caf0e72c588084137c7624ab5fade2d58cb4ffcb8c1d5738f133'
PROBE_UNION = 'b89637ea1c5ab2f0a17f8530b5faa59323f7661e54bf58007daacfabcdff51e7'


def analysis_plan():
    return {'primary_by_task': {task: 'acc' if task == 'winogrande' else 'acc_norm' for task in TASKS},
            'directed_contrasts': [['native', arm] for arm in adapter.ARMS[1:]],
            'two_sided_p': 'exact_mcnemar', 'multiplicity': 'holm_12_across_all_tasks_and_guidances',
            'paired_interval': 'unadjusted_per_contrast_percentile_95', 'paired_bootstrap_draws': 20000,
            'paired_bootstrap_seed': study.BOOTSTRAP_SEED, 'historical_T1_or_other_archived_arms_included': False}


def contract():
    for path, digest in ((ROOT.parent / 'paper/ARCHIVE_HEADROOM_AND_SIX_TASK_REVIEW.md', REVIEW),
                         (ROOT / 'SIX_LOOPCD_INPUT_GEOMETRY_CPU.json', GEOMETRY),
                         (ROOT / 'SIX_LOOPCD_TENSOR_PACKER_CPU.json', PACKING),
                         (PROTOCOL / 'requests/INPUTS.json', INVENTORY),
                         (ROOT / 'SIX_LOOPCD_TECHNICAL_PROBE_UNION.json', PROBE_UNION)):
        study.verify_exact(path, digest)
    profiles = study.read_json(ROOT / 'SIX_LOOPCD_INPUT_GEOMETRY_CPU.json')['tasks']
    replay = study.read_json(ROOT / 'SIX_LOOPCD_TENSOR_PACKER_CPU.json')
    inventory = study.read_json(PROTOCOL / 'requests/INPUTS.json')['tasks']
    if set(profiles) != set(TASKS) or replay['input_profile_sha256'] != GEOMETRY or replay['physical_target_maps_verified'] != 48:
        raise ValueError('Missing independently replayed six-task input geometry')
    union = study.read_json(ROOT / 'SIX_LOOPCD_TECHNICAL_PROBE_UNION.json')
    if (union['source_geometry_sha256'] != GEOMETRY or union['inventory_sha256'] != INVENTORY
            or set(union['tasks']) != set(TASKS)):
        raise ValueError('The complete-question probe union must preserve the original input contract')
    for task, profile in profiles.items():
        supplement = union['tasks'][task]
        prior = {(row['shard'], row['batch']): row for row in profile['geometry_probe_batches']}
        frozen_batches = supplement['geometry_probe_batches']
        full = {(row['shard'], row['batch']): row for row in frozen_batches}
        if (len(full) != len(frozen_batches) or supplement['base_batches'] != len(prior)
                or supplement['added_batches'] != len(full) - len(prior)
                or any(key not in full or any(row.get(name) != value for name, value in full[key].items())
                       for key, row in prior.items())
                or (task != 'hellaswag' and set(full) != set(prior))):
            raise ValueError('The probe union changes an original physical batch')
        if task == 'hellaswag':
            anchors = supplement['hellaswag_anchor_questions']
            if (len(anchors) != 8 or len({row['shard'] for row in anchors}) != 4
                    or len({row['id'] for row in anchors}) != 8 or supplement['complete_questions'] < 8
                    or any(len(set(row['batches'])) != 4 or len(set(row['characters'])) < 2 for row in anchors)):
                raise ValueError('HellaSwag complete-question coverage does not meet the signed review')
        profile.update(supplement)
    _, archived = inputs.signed_inputs()
    sources = inputs.package_files(archived)
    for name, path in (('six_runner', Path(__file__)), ('six_core', Path(core.__file__)),
                       ('adapter', Path(adapter.__file__)), ('candidate_storage', Path(storage.__file__)),
                       ('technical_checks', Path(technical.__file__)), ('seal_codec', Path(frozen.__file__))):
        sources[name] = study.sha256(path)
    bindings = {'review_sha256': REVIEW, 'geometry_sha256': GEOMETRY, 'tensor_packing_sha256': PACKING,
                'inventory_sha256': INVENTORY, 'probe_union_sha256': PROBE_UNION, 'source_sha256': sources}
    return profiles, inventory, bindings


def cuda_runtime():
    import transformers

    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise ValueError('Use the single operator-assigned BF16 GPU')
    torch.backends.cuda.matmul.allow_tf32 = False
    return {'device': torch.cuda.get_device_name(0), 'device_uuid': technical.current_cuda_uuid(),
            'capability': list(torch.cuda.get_device_capability(0)), 'torch': torch.__version__, 'cuda': torch.version.cuda,
            'transformers': transformers.__version__, 'settings': technical.gpu_settings(),
            'dtype': 'torch.bfloat16', 'seed_base': study.BASE_SEED, 'depth': study.DEPTH,
            'model_revision': study.MODEL_REVISION, 'model_lock_sha256': study.MODEL_LOCK_SHA}


def validate_lock(args, bindings):
    job = frozen.document(args.lock, args.lock_sha256)
    fields = {'version', 'type', 'task', 'issued_at', 'bindings', 'analysis', 'runtime', 'clearance_sha256', 'canary_sha256'}
    if (set(job) != fields or job['version'] != 1 or job['type'] != f'six_loopcd_{args.mode}'
            or job['task'] != args.task or job['bindings'] != bindings or job['analysis'] != analysis_plan()
            or frozen.at_time(job['issued_at']) >= frozen.at_time(storage.timestamp())):
        raise ValueError('The operator lock does not bind this scorer, task and mode')
    frozen.checked_bytes(args.allocation_clearance, job['clearance_sha256'])
    if args.mode == 'probe' and (job['canary_sha256'] is not None or args.canary is not None):
        raise ValueError('The technical probe has no preexisting result dependency')
    if args.mode == 'score' and (not job['canary_sha256'] or args.canary is None):
        raise ValueError('Full scoring requires a separate eligible same-device probe receipt')
    return job


def validate_canary(receipt, job, profile):
    wanted = [{name: row[name] for name in ('shard', 'batch', 'target_layout_sha256', 'packing_sha256')}
              for row in profile['geometry_probe_batches']]
    technical_result = receipt['technical']
    counts = technical_result['checks']
    total_tokens = sum(row['target_tokens'] for row in profile['geometry_probe_batches'])
    total_options = sum(row['candidate_branches'] for row in profile['geometry_probe_batches'])
    head_calls = sum(row['native_head_calls'] for row in profile['geometry_probe_batches'])
    complete = profile['complete_questions']
    batch_checks = ('native_hidden_exact', 'first_hidden_exact', 'native_latent_exact', 'first_latent_exact',
                    'native_repeat_hidden_exact', 'first_repeat_hidden_exact', 'native_head_exact', 'first_head_exact',
                    'repeat_heads_exact', 'native_zero_strength_exact', 'receiver_and_projection_dtype')
    if (receipt['status'] != 'PASS_LOCAL_SAME_DEVICE_ONLY' or receipt['task'] != job['task']
            or receipt['bindings'] != job['bindings'] or receipt['runtime'] != job['runtime']
            or receipt['probes'] != wanted or receipt['clearance_sha256'] == job['clearance_sha256']
            or frozen.at_time(receipt['completed_at']) >= frozen.at_time(job['issued_at'])
            or receipt['complete_questions'] != complete
            or receipt['complete_question_ids_sha256'] != profile['complete_question_ids_sha256']
            or receipt['question_ids_with_partial_option_coverage'] != profile['partial_questions']
            or set(technical_result['failed_counts']) != set(counts) or any(technical_result['failed_counts'].values())
            or technical_result['failed_question_ids'] or counts.get('native_option_and_greedy_exact') != total_options
            or any(counts.get(name) != len(wanted) for name in batch_checks)
            or any(counts.get(name) != head_calls for name in ('finite_full_vocab', 'adaptive_strength_absolute'))
            or technical_result['maximum_absolute_errors'].get('adaptive_strength_absolute', float('inf')) > technical.STRENGTH_ATOL
            or any(counts.get(f'{arm}_token_exact_local_repeat') != total_tokens
                   or counts.get(f'{arm}_raw_option_nats') != total_options
                   or counts.get(f'{arm}_normalized_option_nats') != total_options
                   or counts.get(f'{arm}_both_complete_question_argmax') != complete for arm in adapter.ARMS)
            or any(counts.get(f'{arm}_token_nats') != total_tokens for arm in adapter.ARMS[1:])):
        raise ValueError('An incomplete, mismatching or failed technical probe cannot release scoring')


def input_chunks(task, spec, profile, stage, tokenizer):
    source = PROTOCOL / 'requests' / f'{task}.jsonl'
    manifest = PROTOCOL / 'inputs' / f'{task}.jsonl.manifest.json'
    config = spec['config']
    study.verify_exact(source, spec['input_sha256'])
    study.verify_exact(manifest, spec['manifest_sha256'])
    rows, _ = study.read_rows(source)
    stride = config['shard_size']
    chunks = [rows[offset:offset + stride] for offset in range(0, len(rows), stride)]
    realized, cost = study.candidate_chunk_plan(stage, tokenizer, config, chunks)
    if (len(rows) != profile['questions'] or len(set(row['id'] for row in rows)) != len(rows)
            or any(row['benchmark'] != task for row in rows) or len(chunks) != len(profile['batch_shards'])
            or realized != spec['packing_sha256'] or cost != spec['packing_cost']):
        raise ValueError('The loaded tokenizer or original request order changed full input packing')
    return chunks


def run_probes(task, profile, config, chunks, model, tokenizer, legacy, stage, job):
    audit = technical.Audit()
    chosen = {(row['shard'], row['batch']): row for row in profile['geometry_probe_batches']}
    slots, seen = defaultdict(dict), set()
    for shard in dict.fromkeys(key[0] for key in chosen):
        for number, batch in enumerate(core.iter_batches(stage, tokenizer, chunks[shard], config)):
            identity = chosen.get((shard, number))
            if identity is None:
                continue
            seed = core.archive_seed(shard, number)
            record = inputs.batch_record(shard, number, batch, chunks[shard])
            pack_digest = sha256()
            study.update_digest(pack_digest, record)
            if identity['seed'] != seed or identity['packing_sha256'] != pack_digest.hexdigest():
                raise ValueError('The technical probe is no longer its exact archived batch')
            core.probe(stage, legacy, model, batch, chunks[shard], config, identity, audit, slots)
            seen.add((shard, number))
    if seen != set(chosen):
        raise ValueError('Missing one or more locked physical probes')
    complete = core.compare_rows(audit, slots)
    technical_result = audit.redacted()
    partial = len(slots) - complete['complete_questions']
    passed = (all(profile[key] == value for key, value in complete.items())
              and partial == profile['partial_questions'] and not any(technical_result['failed_counts'].values()))
    return {'status': 'PASS_LOCAL_SAME_DEVICE_ONLY' if passed else 'FAIL_LOCAL_SAME_DEVICE', 'task': task,
            'runtime': job['runtime'], 'bindings': job['bindings'], 'clearance_sha256': job['clearance_sha256'],
            'completed_at': storage.timestamp(), **complete,
            'question_ids_with_partial_option_coverage': partial,
            'probes': [{key: row[key] for key in ('shard', 'batch', 'target_layout_sha256', 'packing_sha256')}
                       for row in chosen.values()], 'technical': technical_result}


def expected_shard_cost(spec):
    steps, tokens, heads = (spec[key] for key in ('forward_calls', 'padded_input_tokens', 'native_head_calls'))
    return {'forward_calls': steps, 'padded_input_tokens': tokens, 'dense_loop_token_calls': study.DEPTH * tokens,
            'head_calls': 2 * heads, 'native_head_calls': heads, 'reference_head_calls': heads,
            'reference_coda_passes': steps, 'reference_coda_block_calls': 2 * steps,
            'reference_coda_padded_tokens': tokens, 'vocabulary_normalizations': 3 * heads}


def shard_receipt(path, binding, chunk, computation, planned):
    complete = path.exists()
    if complete:
        saved = study.read_json(path)
        content = saved['content']
        if saved['binding'] != binding or saved['sha256'] != sha256(storage.payload(content)).hexdigest():
            raise ValueError('Cached shard metadata or scoring bytes changed')
    else:
        predictions, cost = computation()
        content = {'predictions': predictions, 'cost': cost}
    core.validate_rows(content['predictions'], chunk)
    cost = content['cost']
    used = {key: cost.get(key) for key in planned}
    if (used != planned or any(type(count) is not int for count in used.values())
            or type(cost.get('seconds')) not in (int, float) or not isfinite(cost['seconds']) or cost['seconds'] <= 0):
        raise ValueError('Archived cost counters do not match the pinned original batched work')
    if not complete:
        study.lock_json(path, {'binding': binding, 'content': content, 'sha256': sha256(storage.payload(content)).hexdigest()})
    return content


def score_task(args, profile, config, chunks, runtime, model, tokenizer, legacy, stage):
    output = {arm: [] for arm in adapter.ARMS}
    costs = Counter()
    for shard, chunk in enumerate(chunks):
        binding = storage.bind_shard(args.lock_sha256, runtime, shard, chunk)

        def compute():
            torch.cuda.synchronize(0)
            torch.cuda.reset_peak_memory_stats(0)
            start = perf_counter()
            rows, counters = core.score_shard(stage, legacy.candidate_row, model, tokenizer, chunk, config, shard)
            torch.cuda.synchronize(0)
            return rows, {**counters, 'seconds': perf_counter() - start,
                          'peak_allocated_bytes': torch.cuda.max_memory_allocated(0),
                          'peak_reserved_bytes': torch.cuda.max_memory_reserved(0)}

        path = args.out / 'shards' / f'{shard:05d}.json'
        receipt = shard_receipt(path, binding, chunk, compute, expected_shard_cost(profile['batch_shards'][shard]))
        for arm in adapter.ARMS:
            output[arm].extend(receipt['predictions'][arm])
        storage.merge_cost(costs, receipt['cost'])
        print(args.task, f'{shard + 1}/{len(chunks)} shards committed', flush=True)
    if profile['planned_joint_cost'] != {key: costs[key] for key in profile['planned_joint_cost']}:
        raise ValueError('Total measured scoring counters do not agree with the frozen workload')
    return {'status': 'FRESH_COMPLETE_PAIRED_TASK', 'task': args.task, 'lock_sha256': args.lock_sha256, 'runtime': runtime,
            'questions': profile['questions'], 'packing_sha256': profile['packing_sha256'], 'cost': dict(costs),
            'rows': {arm: storage.freeze_jsonl(args.out / f'{arm}.jsonl', rows) for arm, rows in output.items()}}


def run(args):
    profiles, specs, bindings = contract()
    job = validate_lock(args, bindings)
    profile, spec = profiles[args.task], specs[args.task]
    if args.mode == 'score':
        validate_canary(frozen.document(args.canary, job['canary_sha256']), job, profile)
    runtime = cuda_runtime()
    if job['runtime'] != runtime:
        raise ValueError('The operator-assigned runtime differs from the locked runtime')
    official = study.verify_model(args.model)
    legacy, stage = inputs.archive_modules()
    args.out.mkdir(parents=True, exist_ok=True)
    import fcntl

    with (args.out / 'WORKER.lock').open('ab') as worker, torch.inference_mode():
        fcntl.flock(worker, fcntl.LOCK_EX | fcntl.LOCK_NB)
        model, tokenizer = legacy.load_model(args.model)
        if model.device != torch.device('cuda', 0) or model.dtype != torch.bfloat16 or (
            tokenizer.bos_token_id, tokenizer.eos_token_id, tokenizer.pad_token_id
        ) != (65504, 65505, 65509):
            raise ValueError('Loaded checkpoint or tokenizer differs from the release')
        study.verify_exact(Path(model.forward.__code__.co_filename), official['files']['raven_modeling_minimal.py'])
        chunks = input_chunks(args.task, spec, profile, stage, tokenizer)
        if args.mode == 'probe':
            target = args.out / 'TECHNICAL.json'
            if target.exists():
                raise FileExistsError(target)
            report = run_probes(args.task, profile, spec['config'], chunks, model, tokenizer, legacy, stage, job)
            report['probe_lock_sha256'] = args.lock_sha256
            print(study.lock_json(target, report), flush=True)
            if report['status'] != 'PASS_LOCAL_SAME_DEVICE_ONLY':
                raise RuntimeError('Local technical checks failed, see the redacted receipt')
        else:
            report = score_task(args, profile, spec['config'], chunks, runtime, model, tokenizer, legacy, stage)
            print(study.lock_json(args.out / 'RESULT_INDEX.json', report), flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('probe', 'score'))
    parser.add_argument('--task', choices=TASKS, required=True)
    for key in ('lock', 'model', 'allocation-clearance', 'out', 'canary'):
        parser.add_argument(f'--{key}', type=Path, required=key != 'canary')
    parser.add_argument('--lock-sha256', required=True)
    run(parser.parse_args())
