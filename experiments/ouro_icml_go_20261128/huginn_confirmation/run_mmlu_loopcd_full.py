"""Execute and resume the locked Huginn MMLU Native/Fixed/Adaptive comparison."""

from argparse import ArgumentParser
from collections import Counter
from datetime import datetime, timezone
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
import os

from . import audit_mmlu_loopcd_full as audit
from . import loopcd_bf16_canary as technical
from . import loopcd_canary_inputs as inputs
from . import loopcd_candidate as adapter
from . import run_huginn_confirmation as study


def timestamp():
    return datetime.now(timezone.utc).isoformat().replace('+00:00', 'Z')


def payload(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode()


def bind_shard(lock_sha, runtime, index, requests):
    ids = [r['id'] for r in requests]
    return {'lock_sha256': lock_sha, 'runtime': runtime, 'shard': index,
            'request_ids_sha256': sha256(payload(ids)).hexdigest()}


def validate_shard(rows, requests, native):
    audit.require(set(rows) == set(audit.FUTURE_ARMS), 'missing or extra full-comparison arm')
    for arm in audit.FUTURE_ARMS:
        for row, request in zip(rows[arm], requests, strict=True):
            choices, gold = request['choices'], request['target']
            chars = [len(choice) for choice in choices]
            audit.require(set(row) == audit.ROWS_FIELDS and (row['id'], row['choices'], row['gold'], row['chars'])
                          == (request['id'], choices, gold, chars), 'candidate row metadata differs from its pinned request')
            raw = row['scores']
            audit.require(len(raw) == 4 and all(type(cell) in (int, float) and Decimal(str(cell)).is_finite() for cell in raw),
                          'missing or non-finite candidate scores')
            norms = [score / size for score, size in zip(raw, chars, strict=True)]
            expected = {'acc': max(range(4), key=raw.__getitem__) == gold,
                        'acc_norm': max(range(4), key=norms.__getitem__) == gold}
            audit.require(all(type(x) is bool for x in row['metrics'].values()) and row['metrics'] == expected,
                          'packed candidate metrics differ from their score argmax')
            if arm == audit.NATIVE:
                archive = native[row['id']]
                audit.require(tuple(Decimal(str(cell)) for cell in raw) == tuple(archive['scores'])
                              and expected == archive['metrics'], f'Native archive parity failed at {row["id"]}')


def shard_cache(path, binding, compute, requests, native):
    if path.exists():
        saved = study.read_json(path)
        audit.require(set(saved) == {'binding', 'content', 'content_sha256'} and saved['binding'] == binding,
                      'existing LoopCD shard binds a different run')
        content = saved['content']
        audit.require(sha256(payload(content)).hexdigest() == saved['content_sha256'], 'shard score or cost digest changed')
        validate_shard(content['predictions'], requests, native)
        return content
    predictions, cost = compute()
    validate_shard(predictions, requests, native)
    content = {'predictions': predictions, 'cost': cost}
    study.lock_json(path, {'binding': binding, 'content': content, 'content_sha256': sha256(payload(content)).hexdigest()})
    return content


def merge_cost(totals, shard):
    for key, amount in shard.items():
        if key in ('peak_allocated_bytes', 'peak_reserved_bytes'):
            totals[key] = max(totals[key], amount)
        else:
            totals[key] += amount


def freeze_jsonl(path, rows):
    raw = b''.join(payload(row) for row in rows)
    expected = sha256(raw).hexdigest()
    with NamedTemporaryFile(mode='wb', dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        handle.write(raw)
    try:
        try:
            os.link(temporary, path)
        except FileExistsError:
            study.verify_exact(path, expected)
    finally:
        temporary.unlink()
    return {'path': path.name, 'rows_sha256': expected}


def validate_inputs(args):
    contract = audit.production_contract()
    lock = audit.document(args.lock, args.lock_sha256)
    audit.check_lock(lock, contract)
    canary = audit.document(args.canary, lock['canary_sha256'])
    audit.check_canary(canary, contract)
    audit.checked_bytes(args.allocation_clearance, lock['allocation_clearance_sha256'])
    audit.require(study.sha256(Path(__file__)) == lock['full_scorer_sha256'], 'running scorer differs from the pre-score lock')
    return contract, lock, canary


def verify_completion(index, out, args, contract, lock, canary):
    audit.check_index(index, lock, args.lock_sha256, canary, contract)
    identities, _ = audit.request_order(inputs.REQUEST, contract)
    expected_native = contract.closed['arm_receipts'][audit.NATIVE]['prediction_sha256']
    archive_scores, archive_decisions, _, _ = audit.row_scores(args.native, expected_native, identities)
    for arm in audit.FUTURE_ARMS:
        path, digest = audit.artifact_path(out, index['predictions'][arm])
        scores, decisions, _, _ = audit.row_scores(path, digest, identities)
        if arm == audit.NATIVE:
            audit.require(scores == archive_scores and decisions == archive_decisions, 'complete Native archive parity failed')


def run(args):
    contract, lock, canary = validate_inputs(args)
    index_path = args.out / 'RESULT_INDEX.json'
    if index_path.exists():
        verify_completion(study.read_json(index_path), args.out, args, contract, lock, canary)
        return
    frozen, _, legacy, stage, requests, _, binding = technical.prepare()
    audit.require(binding == canary['binding'], 'current data, implementation or canary packing differs')
    native, _ = inputs.native_archive(args.native, requests)
    checkpoint = study.verify_model(args.model)
    audit.require(checkpoint['files'] == contract.model_files, 'model snapshot differs from the comparison contract')
    import torch

    want_runtime = canary['runtime']
    runtime = technical.runtime_check(frozen, {'device_uuid': want_runtime['device_uuid'],
                                                'runtime_settings': want_runtime['settings']})
    audit.require(runtime == want_runtime, 'full run runtime differs from validated canary')
    start_path = args.out / 'START.json'
    identity = {'lock_sha256': args.lock_sha256, 'runtime': runtime}
    if start_path.exists():
        previous = study.read_json(start_path)
        audit.require(set(previous) == {'binding', 'started_at'} and previous['binding'] == identity,
                      'output belongs to a different execution')
        started = previous['started_at']
    else:
        started = timestamp()
    audit.require(audit.at_time(lock['sealed_at']) < audit.at_time(started), 'score start must follow lock issuance')
    study.lock_json(start_path, {'binding': identity, 'started_at': started})
    plan = frozen['tasks']['mmlu']
    config = plan['config']
    stride = config['shard_size']
    chunks = [requests[offset:offset + stride] for offset in range(0, len(requests), stride)]
    complete = {arm: [] for arm in audit.FUTURE_ARMS}
    costs = Counter()
    with torch.inference_mode():
        model, tokenizer = legacy.load_model(args.model)
        audit.require(model.device == torch.device('cuda', 0) and str(model.dtype) == runtime['dtype']
                      and (tokenizer.bos_token_id, tokenizer.eos_token_id, tokenizer.pad_token_id)
                      == (runtime['bos'], runtime['eos'], runtime['pad']), 'loaded Huginn runtime differs from canary')
        study.verify_exact(Path(model.forward.__code__.co_filename), checkpoint['files']['raven_modeling_minimal.py'])
        calculated, packing_cost = study.candidate_chunk_plan(stage, tokenizer, config, chunks)
        audit.require(calculated == plan['packing_sha256'] and packing_cost == plan['packing_cost'],
                      'loaded tokenizer changes the complete ordered MMLU packing')

        def compute(index, chunk):
            torch.cuda.synchronize(0)
            torch.cuda.reset_peak_memory_stats(0)
            start = perf_counter()
            rows, cost = adapter.candidate_loopcd_shard(stage, legacy.candidate_row, model, tokenizer, chunk,
                                                       config, shard_index=index)
            torch.cuda.synchronize(0)
            return rows, {**cost, 'seconds': perf_counter() - start,
                          'peak_allocated_bytes': torch.cuda.max_memory_allocated(0),
                          'peak_reserved_bytes': torch.cuda.max_memory_reserved(0)}

        for index, chunk in enumerate(chunks):
            path = args.out / 'shards' / f'{index:05d}.json'
            receipt = shard_cache(path, bind_shard(args.lock_sha256, runtime, index, chunk),
                                  lambda: compute(index, chunk), chunk, native)
            merge_cost(costs, receipt['cost'])
            for arm in audit.FUTURE_ARMS:
                complete[arm].extend(receipt['predictions'][arm])
            print('MMLU_LOOPCD_COMMITTED', index + 1, len(chunks), len(complete[audit.NATIVE]), flush=True)
    audit.require(len(complete[audit.NATIVE]) == contract.questions and len(chunks) == plan['shards'],
                  'final MMLU comparison misses official rows or shards')
    result = {'version': 1, 'type': audit.INDEX_KIND, 'lock_sha256': args.lock_sha256, 'started_at': started,
              'completed_at': timestamp(), 'runtime': runtime, 'packing_sha256': plan['packing_sha256'],
              'model_files_sha256': checkpoint['files'], 'full_scorer_sha256': lock['full_scorer_sha256'],
              'predictions': {arm: freeze_jsonl(args.out / f'{arm}.jsonl', complete[arm]) for arm in audit.FUTURE_ARMS},
              'cost': dict(costs)}
    verify_completion(result, args.out, args, contract, lock, canary)
    print('MMLU_LOOPCD_FULL_RESULT', study.lock_json(index_path, result), flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for key in ('lock', 'canary', 'allocation-clearance', 'native', 'model', 'out'):
        parser.add_argument(f'--{key}', type=Path, required=True)
    parser.add_argument('--lock-sha256', required=True)
    run(parser.parse_args())
