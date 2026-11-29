"""Verify six complete same-device candidate tasks and report locked paired contrasts."""

from argparse import ArgumentParser
from math import isfinite
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.stats import binomtest

from . import run_six_loopcd_candidates as runner


def paired(native, guided, draws, seed):
    native = np.asarray(native, dtype=bool)
    guided = np.asarray(guided, dtype=bool)
    n = native.size
    rescued = int(np.count_nonzero(~native & guided))
    damaged = int(np.count_nonzero(native & ~guided))
    counts = np.array([damaged, n - rescued - damaged, rescued])
    rng = np.random.default_rng(seed)
    bootstrap = rng.multinomial(n, counts / n, size=draws)
    interval = np.quantile((bootstrap[:, 2] - bootstrap[:, 0]) / n, [.025, .975])
    discordant = rescued + damaged
    return {
        'native_correct': int(native.sum()), 'guided_correct': int(guided.sum()),
        'rescued': rescued, 'damaged': damaged, 'delta': (rescued - damaged) / n,
        'unadjusted_ci95': interval.tolist(),
        'exact_mcnemar_p': float(binomtest(rescued, discordant).pvalue) if discordant else 1.,
    }


def holm(contrasts):
    ordered = sorted(contrasts, key=lambda contrast: contrast['exact_mcnemar_p'])
    running = 0.
    for remaining, contrast in zip(range(len(ordered), 0, -1), ordered, strict=True):
        running = max(running, min(1., remaining * contrast['exact_mcnemar_p']))
        contrast['holm_adjusted_p'] = running


def eligible_task(root, task, refs, profile, bindings, runtime):
    if set(refs) != {'index', 'lock', 'clearance', 'canary'}:
        raise ValueError(f'Incomplete evidence references for {task}')
    index_path, index_sha = runner.frozen.artifact_path(root, refs['index'])
    lock_path, lock_sha = runner.frozen.artifact_path(root, refs['lock'])
    clearance, _ = runner.frozen.artifact_path(root, refs['clearance'])
    canary, _ = runner.frozen.artifact_path(root, refs['canary'])
    job = runner.validate_lock(SimpleNamespace(lock=lock_path, lock_sha256=lock_sha, allocation_clearance=clearance,
                                              canary=canary, task=task, mode='score'), bindings)
    if (job['runtime'] != runtime or refs['clearance']['rows_sha256'] != job['clearance_sha256']
            or refs['canary']['rows_sha256'] != job['canary_sha256']):
        raise ValueError(f'Inconsistent runtime or authorization references for {task}')
    runner.validate_canary(runner.frozen.document(canary, job['canary_sha256']), job, profile)
    result = runner.frozen.document(index_path, index_sha)
    expected = {
        'status': 'FRESH_COMPLETE_PAIRED_TASK', 'task': task, 'lock_sha256': lock_sha, 'runtime': runtime,
        'questions': profile['questions'], 'packing_sha256': profile['packing_sha256'],
    }
    required = set(expected) | {'rows', 'cost'}
    if set(result) != required or any(result[key] != value for key, value in expected.items()):
        raise ValueError(f'Completed index does not match the official task and same-device lock for {task}')
    cost = result['cost']
    totals = profile['planned_joint_cost']
    if (set(cost) != set(totals) | {'seconds', 'peak_allocated_bytes', 'peak_reserved_bytes'}
            or any(type(cost[key]) is not int or cost[key] != total for key, total in totals.items())
            or type(cost['seconds']) not in (float, int) or not isfinite(cost['seconds']) or cost['seconds'] <= 0
            or any(type(cost[key]) is not int or cost[key] <= 0
                   for key in ('peak_allocated_bytes', 'peak_reserved_bytes'))
            or cost['peak_allocated_bytes'] > cost['peak_reserved_bytes']):
        raise ValueError(f'Invalid measured cost for {task}')
    return result, index_path.parent


def evaluate(root, document):
    profiles, specs, bindings = runner.contract()
    analysis = runner.analysis_plan()
    required = {'type', 'version', 'runtime', 'bindings', 'analysis', 'tasks', 'analysis_code_sha256'}
    if (set(document) != required or document['type'] != 'six_loopcd_complete_run_index'
            or document['version'] != 1 or document['analysis'] != analysis or document['bindings'] != bindings
            or document['analysis_code_sha256'] != runner.study.sha256(Path(__file__))
            or set(document['tasks']) != set(runner.TASKS)):
        raise ValueError('The comparison index must bind all six full tasks and the locked analysis')
    results, contrasts = {}, []
    for task in runner.TASKS:
        references = document['tasks'][task]
        outcome, task_root = eligible_task(root, task, references, profiles[task], bindings, document['runtime'])
        requests, digest = runner.study.read_rows(runner.PROTOCOL / 'requests' / f'{task}.jsonl')
        if (digest != specs[task]['input_sha256'] or len(requests) != outcome['questions']
                or len({row['id'] for row in requests}) != len(requests)):
            raise ValueError(f'Changed official requests for {task}')
        if set(outcome['rows']) != set(runner.adapter.ARMS):
            raise ValueError(f'Incomplete comparison arms for {task}')
        rows = {}
        for arm in runner.adapter.ARMS:
            path, expected = runner.frozen.artifact_path(task_root, outcome['rows'][arm])
            rows[arm], digest = runner.study.read_rows(path)
            if digest != expected or path.name != f'{arm}.jsonl':
                raise ValueError(f'Invalid {task} prediction source for {arm}')
        runner.core.validate_rows(rows, requests)
        primary = analysis['primary_by_task'][task]
        primary_flags = {arm: [row['metrics'][primary] for row in predictions] for arm, predictions in rows.items()}
        task_contrasts = {}
        for baseline, guidance in analysis['directed_contrasts']:
            contrast = paired(primary_flags[baseline], primary_flags[guidance],
                              analysis['paired_bootstrap_draws'], analysis['paired_bootstrap_seed'])
            task_contrasts[guidance] = contrast
            contrasts.append(contrast)
        correct = {arm: {metric: sum(row['metrics'][metric] for row in predictions)
                         for metric in ('acc', 'acc_norm')} for arm, predictions in rows.items()}
        results[task] = {'questions': len(requests), 'primary': primary, 'correct_counts': correct,
                         'paired_primary': task_contrasts, 'joint_inference_cost': outcome['cost'],
                         'result_index_sha256': references['index']['rows_sha256']}
    holm(contrasts)
    return {'status': 'VERIFIED_SIX_COMPLETE_FRESH_PAIRED_TASKS', 'questions_per_arm': sum(
        task['questions'] for task in results.values()), 'analysis': analysis, 'runtime': document['runtime'],
        'tasks': results}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--bundle-root', required=True, type=Path)
    parser.add_argument('--index', required=True, type=Path)
    parser.add_argument('--index-sha256', required=True)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    index = runner.frozen.document(args.index, args.index_sha256)
    report = evaluate(args.bundle_root, index)
    report['complete_run_index_sha256'] = args.index_sha256
    report['analysis_code_sha256'] = runner.study.sha256(Path(__file__))
    print(runner.study.lock_json(args.out, report))


if __name__ == '__main__':
    main()
