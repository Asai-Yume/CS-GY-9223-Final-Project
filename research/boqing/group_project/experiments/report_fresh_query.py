"""Report the frozen fresh-query confirmation, including unsuccessful runs."""
import csv
import json
import os

os.environ.setdefault('MPLCONFIGDIR', '/private/tmp/de-fresh-query-mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from fresh_query_scan import OUT, DEV, ROOT, SEEDS


def main():
    full = json.loads((OUT / 'full-scan-summary.json').read_text())
    summary = json.loads((OUT / 'policy-summary.json').read_text())
    primary = [r for r in summary if r['audit_group'] == 'primary_repeated']
    labels = {('random', 'direct_proxy'): 'Random LR direct + audit',
              ('random', 'score_routing'): 'Random LR gate0.030 + audit',
              ('nearest_neighbor', 'direct_proxy'): 'NN LR direct + audit',
              ('nearest_neighbor', 'score_routing'): 'NN LR gate0.030 + audit'}
    nn = next(r for r in primary if r['method'] == 'nearest_neighbor' and r['execution'] == 'score_routing')
    full_cost = full['total_known_cached_cost_cny']
    old_rows = json.loads((DEV / 'confidence-routing-2026-12-08/threshold-grid-0005/summary.json').read_text())
    old = next(r for r in old_rows if r['threshold'] == .03)
    with (OUT / 'policy-runs.csv').open(encoding='utf-8-sig') as f:
        runs = list(csv.DictReader(f))
    embedding = json.loads((OUT / 'embedding-config.json').read_text())

    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.8))
    names = ['Full scan', 'Random\ndirect', 'Random\ngate .030', 'NN\ndirect', 'NN\ngate .030']
    totals = [full_cost] + [r['mean_api_cost_cny'] for r in primary]
    axes[0].bar(names, totals, color=['#64748b', '#94a3b8', '#60a5fa', '#fbbf24', '#059669'], width=.65)
    for i, v in enumerate(totals):
        axes[0].text(i, v + .03, f'{v:.3f}', ha='center', fontsize=10, zorder=6,
                     bbox={'facecolor': 'white', 'edgecolor': 'none', 'pad': 1.2})
    for i, r in enumerate(primary, 1):
        # A constant-cost group can differ from its mean by floating-point roundoff.
        assert r['min_api_cost_cny'] <= r['mean_api_cost_cny'] + 1e-12
        assert r['mean_api_cost_cny'] <= r['max_api_cost_cny'] + 1e-12
        axes[0].errorbar(i, r['mean_api_cost_cny'], yerr=[[max(0., r['mean_api_cost_cny'] - r['min_api_cost_cny'])],
                         [max(0., r['max_api_cost_cny'] - r['mean_api_cost_cny'])]], color='#334155', capsize=3, fmt='none')
    axes[0].set(ylabel='API cost (CNY)', ylim=(0, full_cost * 1.22), title='Fresh 10k query: mean cost and observed range')
    bottom = np.zeros(2)
    for stage, color in [('training', '#64748b'), ('routing', '#60a5fa'), ('audit', '#fbbf24'), ('fallback', '#ef4444')]:
        values = np.array([old['mean_' + stage + '_labels'], nn['mean_' + stage + '_labels']])
        if values.any():
            axes[1].bar(['Development\nNN gate .030', 'Fresh query\nNN gate .030'], values, bottom=bottom, color=color, label=stage.capitalize(), width=.55)
        bottom += values
    axes[1].axhline(10000, color='#475569', linestyle='--', linewidth=1)
    axes[1].set(ylabel='DeepSeek rows (mean)', ylim=(0, 11500), title='Same selected policy: where calls are spent')
    axes[1].legend(frameon=False, ncol=2, loc='upper left', fontsize=9)
    for ax in axes:
        ax.grid(axis='y', alpha=.15); ax.set_axisbelow(True)
    fig.suptitle('Fresh-data confirmation with threshold fixed at 0.030', fontsize=14)
    fig.text(.5, .02, 'One new 10k / 1% pool; 5 newly trained models per sampler, 20 audit draws each.\n'
             'Same acquisition / LR / audit rules; historical pool used only for comparison. API-only cost; local compute unpriced.',
             ha='center', fontsize=9, color='#475569')
    fig.tight_layout(rect=[0, .10, 1, .94])
    fig.savefig(OUT / 'fresh-query-comparison.png', dpi=180)
    fig.savefig(OUT / 'fresh-query-comparison.pdf')

    rel = 'artifacts/' + OUT.name + '/'
    feasible = nn['reference_quality_pass_count'] == nn['runs']
    verdict = '在这个fresh query上仍观察到API-only savings，并且全部runs达到reference quality targets。' if feasible and nn['mean_api_savings_fraction'] > 0 else '这个fresh query尚未同时支持全部runs达标和平均API savings；下表保留完整结果。'
    lines = [
        '# Fresh-query confirmation：固定threshold0.030', '',
        '日期：2026-12-08。已完成新10k DBpedia film query的真实DeepSeek full scan、固定LR policies与独立provenance检查。', '',
        f"**预设NN candidate：mean API cost¥{nn['mean_api_cost_cny']:.6f}，相对本pool Full scan¥{full_cost:.6f}的savings为{nn['mean_api_savings_fraction']:.2%}。** {verdict}", '',
        '## 本轮究竟验证什么', '',
        '从官方test split中建立全新10k rows /100 reference films /1% pool，固定negative-class mixture。按row ID、NFKC/case/whitespace-normalized完整text或title排除旧10k development、100-row smoke、已用20k evaluation以及pool内部重复。与这30,100条此前使用的records没有上述重复。', '',
        '冻结的是query-specific training/execution policy：NN、training1000、initial100、batch10、20% random exploration、frozen MiniLM、balanced LR C10、routing gate0.030和原audit。每个新query内重新获取有成本的training labels并训练LR；不是把旧LR weights直接当作可迁移模型。', '',
        'Full scan、Random/direct、Random/gate0.030、NN/direct、NN/gate0.030全部在看新oracle结果前声明。Main summary是每个sampler5个model seeds、每个model20次audit，共100runs/policy；original audit_seed=model_seed的5次另列。阈值、C、sampler、budget、prompt均未根据fresh结果修改。', '',
        '## 主要结果：同一fresh pool', '',
        '| Policy | Mean API cost | API savings | Mean precision | Mean recall | Reference target passes | Audit passes | Census |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
        f"| Full DeepSeek scan | ¥{full_cost:.6f} | 0% | {full['precision']:.2%} | {full['recall']:.2%} | {'1/1' if full['precision'] >= .9 and full['recall'] >= .9 else '0/1'} | — | 1/1 |",
    ]
    for r in primary:
        lines.append(f"| {labels[r['method'],r['execution']]} | ¥{r['mean_api_cost_cny']:.6f} | {r['mean_api_savings_fraction']:.2%} | {r['mean_final_reference_precision']:.2%} | {r['mean_final_reference_recall']:.2%} | {r['reference_quality_pass_count']}/{r['runs']} | {r['audit_pass_count']}/{r['runs']} | {r['census_count']}/{r['runs']} |")
    lines += ['', 'Mean precision/recall是每个run的metrics平均。Final metrics属于完整pipeline，包含paid training answers、routing、audit corrections或fallback；不是standalone LR quality。Audit认证相对DeepSeek oracle，reference metrics独立报告；census可能已经用完全部labels，即使audit pass也没有API savings。', '',
        f'![Fresh query comparison]({rel}fresh-query-comparison.png)', '',
        '## 选定NN gate0.030：与development比较', '',
        '| Setting | Mean API cost | API savings | Mean training | Mean routing | Mean audit | Mean fallback | Mean total oracle rows |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
        f"| Previous development | ¥{old['mean_api_cost_cny']:.6f} | {old['mean_api_savings_fraction']:.2%} | {old['mean_training_labels']:.1f} | {old['mean_routing_labels']:.1f} | {old['mean_audit_labels']:.1f} | {old['mean_fallback_labels']:.1f} | {old['mean_unique_oracle_labels']:.1f} |",
        f"| Fresh query | ¥{nn['mean_api_cost_cny']:.6f} | {nn['mean_api_savings_fraction']:.2%} | {nn['mean_training_labels']:.1f} | {nn['mean_routing_labels']:.1f} | {nn['mean_audit_labels']:.1f} | {nn['mean_fallback_labels']:.1f} | {nn['mean_unique_oracle_labels']:.1f} |", '',
        f"Fresh NN final reference precision range：{nn['min_final_reference_precision']:.2%}–{nn['max_final_reference_precision']:.2%}；recall range：{nn['min_final_reference_recall']:.2%}–{nn['max_final_reference_recall']:.2%}。Audit在50% /80% /100%停止次数分别为{nn['stops_at_0.5']} /{nn['stops_at_0.8']} /{nn['stops_at_1']}。", '',
        '| NN model seed | Training positives | Mean routing rows | Mean audit rows | Mean API cost over20 draws | Audit pass /20 |',
        '| ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for seed in SEEDS:
        rs = [r for r in runs if r['method'] == 'nearest_neighbor' and r['execution'] == 'score_routing' and int(r['model_seed']) == seed and r['audit_group'] == 'primary_repeated']
        avg = lambda name: np.mean([float(r[name]) for r in rs])
        lines.append(f"| {seed} | {rs[0]['training_positives']} | {avg('routing_labels'):.1f} | {avg('audit_labels'):.1f} | ¥{avg('api_cost_cny'):.6f} | {sum(r['audit_pass']=='True' for r in rs)}/20 |")
    lines += ['', '这是1个fresh pool上的5个训练随机seeds与重复audit，不是100个独立queries；不能凭此声称普遍稳定或验证95%coverage。旧pool和新pool的rows/token distribution不同，各自savings都以各自Full scan为分母。', '',
        '## 真实支出与local overhead', '',
        f"本轮真正新增的Full scan成功调用为{full['completed_rows']:,}条，unique response IDs={full['unique_response_ids']:,}；usage：input {full['usage']['prompt_tokens']:,}、output {full['usage']['completion_tokens']:,}，prefix-cache-hit input {full['usage']['prompt_cache_hit_tokens']:,}。成功responses的API valuation为¥{full_cost:.6f}。", '',
        f"实际request attempts={full['ledger_this_invocation']['new_requests']}，HTTP/connection failures={full['ledger_this_invocation']['http_failures']}，parse failures={full['ledger_this_invocation']['parse_failures']}；未释放的failed-request planning reservation为¥{full['ledger_this_invocation']['reserved_cny']:.6f}，失败请求实际billing仍unknown。", '',
        '采用重新核对的[DeepSeek中国区价格](https://api-docs.deepseek.com/zh-cn/quick_start/pricing/)和response usage /timestamps计算；不是账户invoice。420次policy replay没有新增API calls，不能将它们的logical costs相加成真实研究支出。', '',
        f"Full scan本次live wall time={full['wall_seconds']:.2f}秒；fresh pool embeddings compute={embedding['compute_seconds']:.2f}秒（{embedding['device']}）。NN sampler mean={nn['mean_sampler_seconds']:.4f}秒，fit+predict mean={nn['mean_fit_and_predict_seconds']:.4f}秒，audit local compute mean={nn['mean_audit_local_seconds']:.4f}秒。这些是本机phase timings，replay未测policy的live API latency。", '',
        f"选定NN candidate剩余API margin约¥{full_cost-nn['mean_api_cost_cny']:.6f}/query，尚需覆盖local embeddings、sampler、training、routing与audit等开销。Local monetary rate未指定，不把local compute当成免费；当前结论为API-only payoff。", '',
        '## Original-five diagnostic，单独报告', '',
        '| Policy | Runs | Mean API cost | Mean precision | Mean recall |',
        '| --- | ---: | ---: | ---: | ---: |',
    ]
    for r in summary:
        if r['audit_group'] == 'original':
            lines.append(f"| {labels[r['method'],r['execution']]} | {r['runs']} | ¥{r['mean_api_cost_cny']:.6f} | {r['mean_final_reference_precision']:.2%} | {r['mean_final_reference_recall']:.2%} |")
    lines += ['', '主要判断使用预先声明的100次audit summary，不混用original-five中更有利的数；0.030没有因本pool结果改变。其他datasets、N /prevalence expansion、Jev与local monetary valuation仍待完成。', '',
        '## Reproduction与验证', '',
        f'- [Frozen plan]({rel}plan.json)、[data manifest]({rel}manifest.json)、[oracle config]({rel}oracle-config.json)、[full-scan summary]({rel}full-scan-summary.json)。',
        f'- [全部420次policy ledger]({rel}policy-runs.csv)、[summary CSV]({rel}policy-summary.csv)、[training models]({rel}trained-models.csv)、[trajectories]({rel}trajectories.json)。',
        f'- [Verification]({rel}verification.json)覆盖排除重复、10k真实responses、pricing、420次stage masks /outputs /costs /metrics，以及冻结前后的source hashes。',
        '- Scripts：`fresh_query_scan.py prepare/embed/scan` → `fresh_query_evaluate.py` → `verify_fresh_query.py` → `report_fresh_query.py`。Credentials仅用于官方API认证，不保存到artifacts。', '',
    ]
    (ROOT / 'fresh-query-report.md').write_text('\n'.join(lines))
    print('Fresh-query report and PNG/PDF written.')


if __name__ == '__main__':
    main()
