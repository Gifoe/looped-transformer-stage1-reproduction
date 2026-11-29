"""Measure the outcome-constrained headroom of the frozen historical source pairs."""

from argparse import ArgumentParser
from itertools import combinations
import json
from math import comb, isclose
from pathlib import Path
from statistics import mean, stdev
import sys


PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from source_policy.sealing import publish, sha_file


CALIBRATION = 'b6357f69c097465edaf93359eced07f9bf8258ed0452d25c66c23bac80e647ee'


def build_pairs(data):
    sources = data['sources']
    utility = data['source_utilities']
    if len(set(sources)) != 11 or set(utility) != set(sources):
        raise ValueError('Unexpected historical source population')
    archived = {tuple(sorted(item['sources'])): item for item in data['pairs']}
    pairs = {}
    selectors = data['selectors']
    rankings = [{family: pos for pos, family in enumerate(data['rankings'][selector])} for selector in selectors]
    if any(set(rank) != set(sources) or len(rank) != len(sources) for rank in rankings):
        raise ValueError('The source orderings must be frozen complete permutations')
    for edge in combinations(sorted(sources), 2):
        choices = [min(edge, key=rank.__getitem__) for rank in rankings]
        observed = utility[choices[0]] - utility[choices[1]]
        if choices != archived[edge]['winners'] or observed != archived[edge]['utility_difference_pp']:
            raise ValueError(f'Archived choices disagree at {edge}')
        pairs[edge] = {'declared': observed, 'different': choices[0] != choices[1],
                       'baseline_oracle_gain': max(utility[family] for family in edge) - utility[choices[1]]}
    if len(archived) != len(pairs) or not isclose(mean(row['declared'] for row in pairs.values()), data['U_pp'], abs_tol=1e-12):
        raise ValueError('Historical pairs or mean no longer agree')
    return pairs


def moments(pairs, n):
    overlapping, disjoint = [], []
    for (first, x), (second, y) in combinations(pairs.items(), 2):
        into = overlapping if set(first) & set(second) else disjoint
        into.append(x['declared'] * y['declared'])
    if (len(overlapping), len(disjoint)) != (3 * comb(n, 3), 3 * comb(n, 4)):
        raise ValueError('Pair-product strata have incorrect counts')
    square = mean(row['declared'] ** 2 for row in pairs.values())
    shared, separated = mean(overlapping), mean(disjoint)
    # With iid families, disjoint products identify theta**2 and overlapping
    # products identify theta**2 plus the variance of the first projection.
    first = shared - separated
    second = square - 2 * shared + separated
    variance = 4 * first / n + 2 * second / (n * (n - 1))
    counted = (2 * (square - separated) + 4 * (n - 2) * (shared - separated)) / (n * (n - 1))
    if not isclose(variance, counted, rel_tol=1e-12):
        raise ValueError('Projection and direct covariance enumeration do not agree')
    return {'squared_pair_moment_pp2': square, 'overlapping_edge_products': len(overlapping),
            'disjoint_edge_products': len(disjoint), 'mean_overlapping_product_pp2': shared,
            'unconstrained_disjoint_estimate_of_squared_mean_pp2': separated,
            'first_projection_variance_estimate_pp2': first, 'degenerate_residual_variance_estimate_pp2': second,
            'estimated_variance_at_historical_n_pp2': variance}


def headroom(rows):
    changed = [row for row in rows if row['different']]
    primary = mean(row['declared'] for row in rows)
    oracle = mean(row['baseline_oracle_gain'] for row in rows)
    within = sum(row['baseline_oracle_gain'] for row in changed) / len(rows)
    return {'observed_policy_advantage_pp': primary, 'archived_pair_count': len(rows),
            'pair_count_on_which_policy_changes_preservation_choice': len(changed),
            'all_pair_oracle_gap_vs_preservation_pp': oracle,
            'within_disagreement_oracle_gap_vs_preservation_pp': within,
            'remaining_oracle_gap_outside_observed_disagreements_pp': oracle - within,
            'preservation_choices_maximize_archived_utility': sum(row['baseline_oracle_gain'] == 0 for row in rows),
            'absolute_utility_gap_mass_on_disputed_pairs_pp': sum(abs(row['declared']) for row in changed) / len(rows),
            'needed_mean_changed_pair_advantage_for_one_pp': len(rows) / len(changed) if changed else None}


def audit(calibration):
    if sha_file(calibration) != CALIBRATION:
        raise ValueError('Use the immutable 11-family historical source calibration')
    data = json.loads(calibration.read_bytes())
    n = len(data['sources'])
    edges = build_pairs(data)
    full = headroom(list(edges.values()))
    leave_out = {family: headroom([row for pair, row in edges.items() if family not in pair])
                 for family in data['sources']}
    pseudovalues = [n * full['observed_policy_advantage_pp'] - (n - 1) * result['observed_policy_advantage_pp']
                    for result in leave_out.values()]
    if not isclose(stdev(pseudovalues), data['jackknife_pseudovalue_sd_pp'], abs_tol=1e-12):
        raise ValueError('Independent family influence does not reproduce the frozen comparator')
    coefficients = moments(edges, n)
    s1, s2 = (coefficients[key] for key in ('first_projection_variance_estimate_pp2', 'degenerate_residual_variance_estimate_pp2'))
    by_size = {size: {'family_u_statistic_se_pp': (4 * s1 / size + 2 * s2 / (size * (size - 1))) ** 0.5,
                      'invalid_independent_pair_se_pp_for_comparison': ((2 * s1 + s2) / comb(size, 2)) ** 0.5}
               for size in (11, 23, 50, 100)}
    oracle_range = [result['all_pair_oracle_gap_vs_preservation_pp'] for result in leave_out.values()]
    return {'status': 'HISTORICAL_FIXED_PANEL_ORACLE_HEADROOM_AND_VARIANCE_SENSITIVITY', 'calibration_sha256': CALIBRATION,
            'historical_commit': data['commit'], 'panel': data['target'], 'families': n,
            'headroom': full, 'leave_one_family': leave_out,
            'leave_one_all_pair_oracle_gap_range_pp': [min(oracle_range), max(oracle_range)],
            'first_and_second_order_moments': coefficients, 'family_size_sensitivity_fixed_historical_moments': by_size,
            'jackknife_pseudovalue_sd_pp': stdev(pseudovalues), 'historical_oracle_uses_observed_fitted_utilities': True,
            'new_forecasts_fits_or_roster_changes': False}


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--calibration', type=Path, default=PROJECT / 'SOURCE_SELECTION_HISTORICAL_CALIBRATION.json')
    parser.add_argument('--output', type=Path, default=PROJECT / 'paper/ARCHIVE_SOURCE_CHOICE_HEADROOM.json')
    args = parser.parse_args()
    result = audit(args.calibration)
    if args.output.exists():
        if json.loads(args.output.read_bytes()) != json.loads(json.dumps(result)):
            raise ValueError('Existing headroom replay differs from the frozen outputs')
        print(sha_file(args.output))
    else:
        print(publish(args.output, result))
