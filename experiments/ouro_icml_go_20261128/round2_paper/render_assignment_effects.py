"""Plot the independently audited WikiText-103 dose-assignment contrasts."""

from hashlib import sha256
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator


ROOT = Path(__file__).resolve().parent
RESULT_SHA = '9359262c28aa6512e589c5ca0f00dbad3c627541b233a3f5cbb1860073c42a0a'
AUDIT_SHA = 'ae654a61bdae837d535c3fc7bb02335e5da128c218aa8c6b36d8632076538698'
CONTRASTS = (
    ('primary', 'Matched shuffle mean'),
    ('natural_vs_mean', 'Stratum mean'),
    ('natural_vs_single_token_removal', 'Single-position removal'),
    ('natural_vs_native', 'Native, no writes'),
)


def read_locked(filename, expected):
    contents = (ROOT / 'evidence' / filename).read_bytes()
    if sha256(contents).hexdigest() != expected:
        raise ValueError(f'Evidence differs from the pinned result: {filename}')
    return json.loads(contents)


def main():
    result = read_locked('RESULT.json', RESULT_SHA)
    audit = read_locked('INDEPENDENT_OUTCOME_CHECK.json', AUDIT_SHA)
    if audit['result_sha256'] != RESULT_SHA or audit['rows'] != 2048:
        raise ValueError('Independent audit does not cover the pinned confirmation result')
    plt.rcParams.update({
        'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'DejaVu Sans'],
        'font.size': 8, 'pdf.fonttype': 42, 'axes.linewidth': .7,
    })
    fig, ax = plt.subplots(figsize=(3.24, 1.8))
    ax.axvspan(-.01, .01, color='#e9eff5', zorder=0)
    ax.axvline(0, color='#777777', linewidth=.65, zorder=1)
    for idx, (key, _) in enumerate(CONTRASTS):
        value = result[key]['mean']
        low, high = result[key]['ci95']
        color = '#0f4d92' if key == 'primary' else '#545454'
        ax.errorbar(value, idx, xerr=[[value - low], [high - value]], fmt='o',
                    color=color, markersize=4.1, linewidth=1.05, capsize=2, zorder=2)
    ax.set_yticks(range(len(CONTRASTS)), [label for _, label in CONTRASTS])
    ax.set_ylim(3.5, -.5)
    ax.set_xlim(-.0235, .0125)
    ax.xaxis.set_major_locator(MultipleLocator(.01))
    ax.xaxis.set_major_formatter('{x:.2f}')
    ax.set_xlabel('Log-probability difference (nats)')
    ax.tick_params(axis='y', length=0)
    ax.spines[['top', 'right', 'left']].set_visible(False)
    fig.subplots_adjust(left=.40, right=.98, top=.99, bottom=.26)
    destination = ROOT / 'figures'
    destination.mkdir(exist_ok=True)
    fig.savefig(destination / 'dose_assignment_effects.pdf')
    fig.savefig(destination / 'dose_assignment_effects.png', dpi=300)
    plt.close(fig)


if __name__ == '__main__':
    main()
