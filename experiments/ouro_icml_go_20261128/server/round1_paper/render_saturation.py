"""Render the frozen Round 1 MMLU mechanism evidence."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
PINNED = {
    'CAPTURE.json': '4b43cf51fb2c57e9ca81365bee0410b9f2e65acc239e8a3f0aeb5759e1d6ea86',
    'SUMMARY.json': 'bcdedc3966a3ce972ac69aeeb5fff73519c6647ac97542cb8f5bcee440ef17b0',
    'INDEPENDENT_CHECK.json': '8da6d08016b77c8f7d082ff07b592667c1e80b9f6b406a84f150505cd8bfa2e4',
    'ITEM_RESULTS.json': '58e91af5e4dfd7edc493694fb1bc9247203ca9e9c26602d515a07aad6b141f05',
}
BLUE, RED, GRAY, INK = '#0F4D92', '#B64342', '#767676', '#272727'


def load(name):
    raw = (ROOT / 'evidence' / name).read_bytes()
    if sha256(raw).hexdigest() != PINNED[name]:
        raise ValueError(f'Round 1 evidence differs from its locked bytes: {name}')
    return json.loads(raw)


def heading(ax, letter, title):
    ax.text(-0.09, 1.12, letter, transform=ax.transAxes, size=10, weight='bold', va='baseline')
    ax.set_title(title, loc='left', pad=11, fontweight='medium')


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT / 'figures')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    audited = load('INDEPENDENT_CHECK.json')
    capture = load('CAPTURE.json')['features']
    summary = load('SUMMARY.json')
    items = load('ITEM_RESULTS.json')
    cap = audited['canonical_scalar']
    uncapped = np.array([row['uncapped'] for row in capture])
    saturated_count = np.count_nonzero(uncapped > cap)
    native = np.array([row['scores']['native_zero']['accuracy'] for row in items], dtype=bool)
    edited = np.array([row['scores']['natural']['accuracy'] for row in items], dtype=bool)
    rescued, degraded = np.count_nonzero(~native & edited), np.count_nonzero(native & ~edited)
    if (len(capture), len(items), rescued, degraded) != (
        audited['n_capture'], audited['n_paired'], audited['rescued'], audited['degraded']
    ):
        raise ValueError('Counts differ from the independent audit')

    plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'DejaVu Sans'],
                         'font.size': 8, 'axes.linewidth': .7, 'axes.spines.top': False,
                         'axes.spines.right': False, 'text.color': INK, 'axes.labelcolor': INK,
                         'xtick.color': INK, 'ytick.color': INK, 'pdf.fonttype': 42})
    fig, (dose, paired, parity) = plt.subplots(1, 3, figsize=(7.0, 2.05), gridspec_kw={'width_ratios': [1.18, 1, 1]})
    heading(dose, 'a', 'Deployed scalar')
    dose.hist(uncapped, bins=np.linspace(.65, .92, 19), color=BLUE, alpha=.86, rwidth=.92)
    dose.axvline(cap, color=RED, linewidth=1.1, linestyle='--')
    dose.set(xlim=(.41, .93), xticks=[.45, .6, .75, .9], xlabel='Unclipped scalar', ylabel='Questions')
    dose.text(.475, .93, f'{saturated_count}/{len(capture)}\nat +{cap:.2f}', va='top', color=RED,
              transform=dose.get_xaxis_transform(), fontsize=7.5)

    heading(paired, 'b', 'Paired answer changes')
    for label, color, count, y in [('Rescued', BLUE, rescued, 1), ('Degraded', RED, degraded, 0)]:
        paired.barh(y, count, color=color, alpha=.86, height=.35)
        paired.text(count + .95, y, str(count), ha='left', va='center')
    paired.set(xlim=(0, 32), ylim=(-.4, 1.65), xticks=[0, 10, 20, 30], yticks=[0, 1],
               yticklabels=['Degraded', 'Rescued'], xlabel='Questions')
    paired.spines['left'].set_visible(False)
    paired.tick_params(axis='y', length=0)
    paired.text(0, 1.47, f'Native {native.sum()}/{len(items)}   FixW {edited.sum()}/{len(items)}',
                va='center', fontsize=7.25)

    heading(parity, 'c', 'Identity check')
    identity = summary['identity']
    criterion = 1e3 * identity['limit_nats']
    observed = 1e3 * identity['weighted_mean_max_logp_abs_error_nats']
    parity.axvline(criterion, color=GRAY, linewidth=1.0, linestyle='--')
    parity.barh(0, observed, height=.29, color=RED, alpha=.86)
    parity.text(criterion, .47, f'{criterion:.1f} limit', ha='center', va='center', color=GRAY,
                bbox={'facecolor': 'white', 'edgecolor': 'none', 'pad': 1.2})
    parity.text(observed + .12, 0, f'{observed:.2f}', ha='left', va='center', color=RED)
    parity.set(xlim=(0, 2.65), ylim=(-.51, .94), xticks=[0, 1, 2], yticks=[],
               xlabel=r'Mean max error ($10^{-3}$ nats)')
    parity.spines['left'].set_visible(False)

    fig.tight_layout(w_pad=1.15)
    fig.savefig(args.out / 'round1_gate_saturation.pdf', bbox_inches='tight')
    fig.savefig(args.out / 'round1_gate_saturation.png', dpi=300, bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    main()
