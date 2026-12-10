"""Write the complete threshold table and export a standalone cost figure."""
import json
import os
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', '/private/tmp/de-threshold-grid-mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from sweep_threshold_005 import DEST, STAGES


def main():
    summary = json.loads((DEST / 'summary.json').read_text())
    full = json.loads((DEST / 'verification.json').read_text())['full_scan_api_cost_cny']
    dense = [r for r in summary if r['threshold'] <= .1]
    best = min(summary, key=lambda r: r['mean_api_cost_cny'])
    x = np.array([r['threshold'] for r in dense])
    mean = np.array([r['mean_api_cost_cny'] for r in dense])
    low = np.array([r['min_api_cost_cny'] for r in dense])
    high = np.array([r['max_api_cost_cny'] for r in dense])
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(2, 1, figsize=(10.8, 8.1), sharex=True, gridspec_kw={'height_ratios': [1, 1]})
    axes[0].fill_between(x, low, high, color='#cbd5e1', alpha=.65, label='Observed min-max; not a confidence interval')
    axes[0].plot(x, mean, 'o-', color='#2563eb', markersize=4, linewidth=2, label='Mean total API cost')
    axes[0].axhline(full, color='#475569', linestyle='--', linewidth=1.3, label=f'Full scan: CNY {full:.3f}')
    axes[0].scatter([best['threshold']], [best['mean_api_cost_cny']], color='#059669', s=70, zorder=5)
    axes[0].annotate(f"Lowest mean in tested grid\n{best['threshold']:.3f}: CNY {best['mean_api_cost_cny']:.3f}",
                     xy=(best['threshold'], best['mean_api_cost_cny']), xytext=(.012, 1.39),
                     arrowprops={'arrowstyle': '->', 'color': '#059669'}, color='#047857', fontsize=10)
    axes[0].set(ylabel='API cost (CNY)', ylim=(.95, 1.97))
    axes[0].legend(loc='upper right', frameon=False, fontsize=9)
    values = [np.array([r['mean_' + stage + '_labels'] for r in dense]) for stage in STAGES]
    bottom = np.zeros(len(dense))
    for stage, values_stage, color in zip(STAGES, values, ['#64748b', '#60a5fa', '#fbbf24', '#ef4444']):
        if values_stage.any():
            axes[1].bar(x, values_stage, bottom=bottom, width=.0039, color=color, label=stage.capitalize())
        bottom += values_stage
    axes[1].axhline(10000, color='#475569', linestyle='--', linewidth=1)
    axes[1].set(ylabel='DeepSeek rows (mean)', xlabel='Threshold: LR raw-score cutoff', ylim=(0, 11300))
    axes[1].legend(loc='upper right', frameon=False, ncol=3, fontsize=9)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([f'{t:.3f}' for t in x], rotation=55, ha='right', fontsize=9)
    axes[1].set_xlim(-.003, .103)
    for ax in axes:
        ax.grid(axis='y', alpha=.18); ax.set_axisbelow(True)
    fig.suptitle('Threshold sweep: lower routing cost can trigger more audit work', fontsize=14, y=.98)
    fig.text(.5, .02, 'Same 10k development pool; 5 frozen NN1000 models, 20 audit draws each per threshold.\n'
             'Unchanged audit. Historical API valuation; local compute unpriced. Broad controls are in the report.',
             ha='center', fontsize=9, color='#475569')
    fig.tight_layout(rect=[0, .075, 1, .95])
    fig.savefig(DEST / 'threshold-cost-sweep.png', dpi=180)
    fig.savefig(DEST / 'threshold-cost-sweep.pdf')

    rel = 'artifacts/dbpedia-film-10k-p001-v1/confidence-routing-2026-12-08/threshold-grid-0005/'
    lines = [
        '# 每隔0.005的 threshold sweep', '',
        '日期：2026-12-08。已完成24个 thresholds ×5个 frozen models ×20次 audit draws，共2,400次 cache replay；新增 API calls=0、新增 model fits=0。', '',
        '**在当前 grid 与当前10k development pool 上，0.030的平均 API cost 最低：¥1.021089，比 Full scan ¥1.798081 少43.21%。** 0.025为¥1.027904，两者仅差约¥0.0068/query；不能将这一个pool上的细小差异解释成普遍最优threshold。', '',
        '## 固定的 comparison', '',
        '- Dense grid：0.000至0.100，step=0.005；additional controls：0.200、0.500、1.000。',
        '- 使用此前同5个 NN discovery /training1000 /LR C10 models的固定scores与training IDs；没有重训或重新选择examples。',
        '- 每个model使用原先相同的20个audit seeds，共100次/threshold。是同一批data上的audit randomness，不是100个独立datasets。',
        '- 未知row的score低于threshold则暂时no，否则交给DeepSeek；保留paid training answers，再用原audit检查。',
        '- 原5个audit checkpoints、bounds、precision/recall lower-bound targets均不变；quality certification仍相对DeepSeek oracle，reference quality另报。',
        '- 全部replay使用已有oracle cache，cost按历史CNY token usage计算；local compute未计价，replay runtime不是live API latency。', '',
        f'![Threshold cost sweep]({rel}threshold-cost-sweep.png)', '',
        '## 完整结果', '',
        '每行100次audit。Total rows包括training、routing、audit与remaining fallback，不重复计数。最后三列是audit停在50%、80%、100%的次数。', '',
        '| Threshold | Mean API cost | API savings | Mean total rows | Stop50 | Stop80 | Stop100 |',
        '| ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for r in summary:
        lines.append(f"| {r['threshold']:.3f} | ¥{r['mean_api_cost_cny']:.6f} | {r['mean_api_savings_fraction']:.2%} | {r['mean_unique_oracle_labels']:,.2f} | {r['stops_at_0.5']} | {r['stops_at_0.8']} | {r['stops_at_1']} |")
    lines += [
        '', 'Threshold0已把全部unknown rows交给oracle，audit在首个checkpoint检查空区域，不产生额外calls，因此上表Stop50/80/100都为0；成本仍等于Full scan。Threshold1没有additional routing，100次都达到census且frozen pre-audit output未通过certification，最终使用full oracle结果，savings为0。', '',
        '## 为什么0.035开始变贵', '',
        '0.005–0.030排除区在这5个models上没有oracle positives，全部audit都在50%checkpoint通过。随着threshold升高，提前routing减少，total API cost逐步下降。', '',
        '从0.030升到0.035，mean routing由384.4减到313.8，但mean audit由4,308增加到5,099.43：有些model把一个oracle positive放进了auto-no区域，100次中29次需要80%checkpoint。最终mean total rows由5,692.4增至6,413.23，API cost由¥1.0211升至¥1.1509。', '',
        '0.035以后的局部起伏同时受到audit抽样与coarse checkpoints影响；不能把每个小幅波动都当作新的机制。相同随机seed在不同大小的候选区域会产生不同row permutation，本研究没有挑选有利的audit draw。', '',
        '## Quality与结果边界', '',
        '2,400次最终reference precision/recall均达到90%/90%；final quality可能受oracle修正或fallback帮助，不能用它单独证明proxy划算。', '',
        '在0.005–0.100范围，全部audit通过且无full fallback；reference recall均为98%，reference precision范围97.03%–98.99%。有时比full oracle的reference precision更高，是auto-no恰好去掉oracle的false positives，不是已证明LR优于oracle，也没有使用reference labels免除audit。', '',
        '0.030的100次均为reference precision97.03%、recall98%，outputs与Full DeepSeek一致；每次保留4,296–4,318条未经oracle查询的auto-no。Threshold0.500有32/100次达到census；threshold1全部census。必须同时看cost、audit pass与fallback/census。', '',
        '每个model单独取20次audit的mean，最低cost对应threshold依次为seed11:0.030、seed23:0.035、seed37:0.040、seed53:0.030、seed71:0.030。跨model平均最优不等于每个model都最优。', '',
        '## 对下一步的含义', '',
        '把0.030作为当前development candidate是合理的，0.020–0.030也形成接近的低成本区域。下一步应先冻结candidate与comparison规则，再在fresh query pool验证payoff；不继续根据fresh结果逐次改threshold并把它称为independent confirmation。', '',
        '本轮是用户请求的post-hoc development sweep。Original primary threshold0.1、以前的0.01 /0.03记录均保留；从24个thresholds中选最便宜者没有自动获得simultaneous /post-selection95% guarantee。这个实验支持“routing与audit共同决定cost”的机制，尚未证明跨dataset、N或prevalence的break-even boundary。', '',
        '## Artifacts与验证', '',
        f'- [Plan]({rel}plan.json)、[完整2,400次ledger]({rel}per-run.csv)、[汇总CSV]({rel}summary.csv)、[每个model的mean]({rel}by-model.csv)。',
        f'- [Stage/output masks]({rel}policy-masks.npz)、[每次audit的checkpoints与bounds]({rel}audit-looks.jsonl)。',
        f'- [Verification]({rel}verification.json)、[独立重建检查]({rel}independent-verification.json)、[PDF figure]({rel}threshold-cost-sweep.pdf)。',
        '- 500个与既有study重叠的replays准确复现；35个原routing artifacts保持原hash。独立重建覆盖2,400次的paid rows、stage costs、outputs、metrics与audit抽样/停止，含200次boundary controls。',
        '- 运行入口依次为`sweep_threshold_005.py`、`verify_threshold_sweep.py`、`report_threshold_sweep.py`；均不调用付费API。', '',
    ]
    report = Path(__file__).with_name('threshold-grid-report.md')
    report.write_text('\n'.join(lines))
    print('Wrote report, PNG and PDF.')


if __name__ == '__main__':
    main()
