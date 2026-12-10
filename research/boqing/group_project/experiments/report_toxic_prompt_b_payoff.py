"""Summarize the measured API savings at different tolerances for quality loss."""
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

OUT = Path(__file__).resolve().parent / 'artifacts/toxic-prompt-b-payoff-v1'
METHODS = {'random': 'Random', 'nearest_neighbor': 'NN', 'cluster_bandit': 'Cluster-bandit',
           'query_guided': 'Query-guided'}
COLORS = ['#285e81', '#bb5933', '#378171', '#775890']


def policy_key(row):
    return (row['method'], int(row['budget']), row['execution'], float(row['gate']), float(row['audit_target']))


def write_stability(policies, full, tolerances):
    with (OUT / 'observed-frontier.csv').open() as stream:
        best_means = {(r['method'], int(r['allowed_loss_pp_each'])): r for r in csv.DictReader(stream)}
    chosen = []
    for method in METHODS:
        for pp in tolerances:
            eligible = [r for r in policies if r['method'] == method and float(r['audit_target']) > 0
                        and all(float(r[k + '_seed_min']) + pp / 100 + 1e-12 >= full[k] for k in ('precision', 'recall'))]
            stable = min(eligible, key=lambda r: float(r['api_cny']))
            for rule, row in [('mean_of_seeds', best_means[method, pp]), ('all_five_seed_means', stable)]:
                chosen.append({'rule': rule, 'allowed_loss_pp_each': pp, **{k: row[k] for k in policies[0]}})
    wanted = {policy_key(r) for r in chosen}
    seed_runs = defaultdict(lambda: defaultdict(list))
    with gzip.open(OUT / 'policy-runs.csv.gz', 'rt') as stream:
        for row in csv.DictReader(stream):
            if policy_key(row) in wanted:
                seed_runs[policy_key(row)][row['seed']].append((float(row['precision']), float(row['recall'])))
    for row in chosen:
        groups = seed_runs[policy_key(row)]
        assert len(groups) == 5 and all(len(r) == 20 for r in groups.values())
        tolerance = row['allowed_loss_pp_each'] / 100 + 1e-12
        row['seeds_within_tolerance'] = sum(mean(p for p, _ in group) + tolerance >= full['precision'] and
                                            mean(r for _, r in group) + tolerance >= full['recall']
                                            for group in groups.values())
        assert row['rule'] != 'all_five_seed_means' or row['seeds_within_tolerance'] == 5
    with (OUT / 'seed-stability.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(chosen[0]))
        writer.writeheader()
        writer.writerows(chosen)
    return chosen


def plot(policies, stability):
    fig, (quality, audit) = plt.subplots(1, 2, figsize=(11.3, 4.9))
    fig.subplots_adjust(left=.075, right=.975, top=.765, bottom=.235, wspace=.30)
    fig.suptitle('Toxic Conversations  |  How much of the API bill can the proxy save?',
                 x=.012, ha='left', y=.98, fontsize=16, fontweight='bold')
    fig.text(.013, .87, '1,200 comments   ·   Full DeepSeek B scan ¥0.2463   ·   '
             'Human-label Precision 26.94%, Recall 70.80%', fontsize=10.5, color='#3b4b55')
    for (method, label), color, marker in zip(METHODS.items(), COLORS, ['o', 's', '^', 'D']):
        series = [r for r in stability if r['method'] == method and r['rule'] == 'all_five_seed_means'
                  and r['allowed_loss_pp_each'] <= 5]
        quality.plot([r['allowed_loss_pp_each'] for r in series], [100 * float(r['savings']) for r in series],
                     label=label, color=color, marker=marker, markersize=5, linewidth=1.8)
    quality.set_title('Best audited savings within the observed quality limit', loc='left', fontsize=10.5, pad=10)
    quality.set_xlabel('Allowed drop in both Precision and Recall (pp)')
    quality.set_xticks([0, 1, 2, 3, 4, 5])
    quality.set_yticks([0, 10, 20, 30])
    quality.set_ylim(-1.5, 32)
    quality.legend(ncol=2, loc='upper left', fontsize=8.5, frameon=False, handlelength=1.5)
    for target, color, style, marker in [(0., '#65727a', '--', 'o'), (.70, '#bb5933', '-', 's'),
                                          (.80, '#285e81', '-', '^'), (.90, '#775890', '-', 'D')]:
        series = [r for r in policies if r['method'] == 'nearest_neighbor' and int(r['budget']) == 200
                  and r['execution'] == 'routing' and float(r['audit_target']) == target]
        series.sort(key=lambda r: float(r['gate']))
        label = f'{target:.0%} audit' if target else 'No audit'
        audit.plot([float(r['gate']) for r in series], [100 * float(r['savings']) for r in series],
                   label=label, color=color, linestyle=style, marker=marker, linewidth=1.7, markersize=4)
    audit.set_title('NN with a fixed budget of 200 training labels', loc='left', fontsize=10.5, pad=10)
    audit.set_xlabel('Routing threshold')
    audit.set_xticks([.03, .10, .20, .30, .40, .50])
    audit.legend(ncol=2, loc='upper left', fontsize=8.5, frameon=False, handlelength=1.5)
    for ax in (quality, audit):
        ax.set_ylabel('API savings')
        ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        ax.spines[['top', 'right']].set_visible(False)
        ax.spines[['left', 'bottom']].set_color('#a6afb3')
        ax.grid(axis='y', alpha=.18)
        ax.tick_params(length=0, labelsize=9, pad=5)
    fig.text(.013, .053, 'Left: each of five training-seed averages satisfies the stated limit on this pool.  '
             'Right: audit targets refer to agreement with Full B.', fontsize=9, color='#46545b')
    for ext in ['png', 'pdf']:
        fig.savefig(OUT / ('cost-quality.' + ext), dpi=180, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    summary = json.loads((OUT / 'summary.json').read_text())
    with (OUT / 'policies.csv').open() as stream:
        policies = list(csv.DictReader(stream))
    stability = write_stability(policies, summary['full_B'], (0, 1, 2, 5, 10))
    plot(policies, stability)
