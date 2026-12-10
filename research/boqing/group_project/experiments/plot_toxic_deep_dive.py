"""Plot human vote agreement and the cost of routing on the natural query pool."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

OUT = Path(__file__).resolve().parent / 'artifacts' / 'toxic-deep-dive-v1'


def main():
    summary = json.loads((OUT / 'summary.json').read_text())
    bands = summary['votes']['vote_bands']
    gates = summary['gate_ablation']
    natural = next(item for item in summary['settings'] if item['setting'] == 'natural/all-train')
    figure, (votes, costs) = plt.subplots(1, 2, figsize=(12.6, 4.9))
    figure.subplots_adjust(left=.155, right=.96, bottom=.24, top=.78, wspace=.43)
    figure.suptitle('Toxic Conversations  |  Model agreement and API cost',
                    x=.015, ha='left', y=.982, fontsize=17, fontweight='bold')

    labels = ['0%', '>0 to <25%', '25 to <50%', '50%', '>50 to <75%', '75 to <100%', '100%']
    y = range(len(bands))
    rates = [100 * band['yes_rate'] for band in bands]
    colors = ['#367493'] * 3 + ['#654c83'] * 4
    votes.barh(y, rates, color=colors, height=.67)
    votes.set_yticks(list(y), [f"{label}  ({band['n']:,})" for label, band in zip(labels, bands)])
    votes.invert_yaxis()
    for i, rate in enumerate(rates):
        votes.text(rate + 1.2, i, f'{rate:.1f}%', va='center', fontsize=9)
    votes.set_title('DeepSeek yes rate by human toxic vote share', loc='left', fontsize=11.5, pad=14)
    votes.set_xlim(0, 108)
    votes.set_xticks([0, 25, 50, 75, 100])
    votes.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    votes.set_xlabel('Comments receiving a DeepSeek yes')

    y = list(range(len(gates)))
    totals = [0.] * len(gates)
    assert all(row['fallback_rows'] == 0 for row in gates)
    for key, label, color in [('training_cny', 'Training', '#efbf78'),
                              ('routing_cny', 'Routing', '#367493'),
                              ('audit_fallback_cny', 'Audit', '#99baae')]:
        values = [row[key] for row in gates]
        costs.barh(y, values, left=totals, height=.57, color=color, label=label)
        totals = [base + value for base, value in zip(totals, values)]
    costs.axvline(natural['full_cost_cny'], color='#343a40', lw=1, ls='--')
    for i, total in enumerate(totals):
        costs.text(natural['full_cost_cny'] + .17, i, f'¥{total:.2f}', va='center', fontsize=9)
    costs.set_yticks(y, [f"Gate {row['gate']:.2f}" for row in gates])
    costs.invert_yaxis()
    costs.set_xlim(0, natural['full_cost_cny'] + 1.45)
    costs.set_xticks([0, 2, 4, 6, 8])
    costs.set_xlabel('Mean API cost per query (CNY)')
    costs.set_title('API cost as the routing threshold increases', loc='left', fontsize=11.5, pad=14)
    costs.legend(loc='upper left', bbox_to_anchor=(0, -.23), ncol=3, frameon=False,
                 borderaxespad=0, fontsize=9, handlelength=1)

    for axis in (votes, costs):
        axis.spines[['top', 'right', 'left']].set_visible(False)
        axis.spines['bottom'].set_color('#9ca3a7')
        axis.grid(axis='x', alpha=.18)
        axis.set_axisbelow(True)
        axis.tick_params(axis='both', length=0, labelsize=9, pad=5)
    figure.text(.015, .026, 'Left: 48,998 uniquely matched comments. Parentheses give group sizes.     '
                'Right: 49,880 comments, 5 training seeds × 20 audits per gate. Dashed line marks Full scan.',
                fontsize=9, color='#48545a')
    for extension in ['png', 'pdf']:
        figure.savefig(OUT / f'toxic-deep-dive.{extension}', dpi=180, facecolor='white')
    plt.close(figure)


if __name__ == '__main__':
    main()
