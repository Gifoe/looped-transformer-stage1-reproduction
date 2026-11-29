"""Reconcile V6 Wave 1B aggregate masking and readout comparisons."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import math
from pathlib import Path


SOURCE_SHA = '703f9b2215c746611606937b18b7b486df3b92e2170c142480cd9f3c531bda92'
POSITION_COUNTS = {'arc_c': 1172, 'hellaswag_1500': 1500}
TASK_COUNTS = {'arc_challenge': 500, 'arc_easy': 500, 'sciq': 500, 'obqa': 500,
               'csqa': 500, 'logiqa': 500, 'truthfulqa_mc1': 500, 'aqua_rat': 254}
CONTROLLERS = ('best_zerolabel', 'pareto_zeronll')


def count(rate, n):
    value = round(rate * n)
    if not 0 <= value <= n or not math.isclose(value, rate * n, rel_tol=0, abs_tol=1e-9):
        raise ValueError('Rate and population do not reconcile')
    return value


def audit(raw):
    if sha256(raw).hexdigest() != SOURCE_SHA:
        raise ValueError('Wave 1B archive changed')
    source = json.loads(raw)
    position = {}
    for task, n in POSITION_COUNTS.items():
        correct = {arm: count(arm_values[task], n) for arm, arm_values in source['position_ablation'].items()}
        if set(correct) != {'native', 'prompt_only', 'first_only', 'cont_only', 'all'}:
            raise ValueError('A mask arm is missing')
        contrast = correct['all'] - correct['first_only'] - correct['cont_only'] + correct['native']
        position[task] = {'n': n, 'correct': correct, 'all_minus_native_pp': 100 * (correct['all'] - correct['native']) / n,
                          'all_minus_continuation_pp': 100 * (correct['all'] - correct['cont_only']) / n,
                          'aggregate_factorial_interaction_pp': 100 * contrast / n}
    domains = source['cross_domain_internal_agreement']
    if set(domains) != set(TASK_COUNTS):
        raise ValueError('Missing completed internal-agreement domain')
    cross_domain = {}
    for task, n in TASK_COUNTS.items():
        row = domains[task]
        if row['n'] != n:
            raise ValueError(f'Changed domain size for {task}')
        base = row['native']
        comparisons = {}
        for label in CONTROLLERS:
            now = row[label]
            comparisons[label] = {'delta_cloze_accuracy_pp': 100 * (count(now['cloze_acc'], n) - count(base['cloze_acc'], n)) / n,
                                  'delta_mc_cloze_agreement_pp': 100 * (count(now['mc_cloze_agree'], n) - count(base['mc_cloze_agree'], n)) / n,
                                  'delta_mc_to_cloze_kl_nats': now['mean_kl_mc_to_clz'] - base['mean_kl_mc_to_clz']}
        cross_domain[task] = {'n': n, 'native': base, 'controller_contrasts': comparisons}
    return {'source_sha256': SOURCE_SHA, 'position_ablation': position, 'cross_domain_internal_agreement': cross_domain,
            'prior_debiasing': source['prior_debiasing'], 'archived_seconds': source['seconds'],
            'paired_item_predictions_present': False, 'replicates_or_confidence_intervals_recovered': False}


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.input.read_bytes()), indent=2, sort_keys=True))
