"""Report the prespecified nested10k/50k study without selecting new settings."""
import csv
import json
import os

os.environ.setdefault('MPLCONFIGDIR', '/private/tmp/de-scale-query-mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from fresh_query_scan import ROOT, SEEDS
from scale_query import DEST, LARGE, SMALL

LABELS = {('random', 'direct_proxy'): 'Random LR direct + audit',
          ('random', 'score_routing'): 'Random LR gate0.030 + audit',
          ('nearest_neighbor', 'direct_proxy'): 'NN LR direct + audit',
          ('nearest_neighbor', 'score_routing'): 'NN LR gate0.030 + audit'}
COLORS = ['#94a3b8', '#60a5fa', '#fbbf24', '#059669']


def read_pool(directory):
    full = json.loads((directory / 'full-scan-summary.json').read_text())
    summaries = json.loads((directory / 'policy-summary.json').read_text())
    primary = [r for r in summaries if r['audit_group'] == 'primary_repeated']
    with (directory / 'policy-runs.csv').open(encoding='utf-8-sig') as f:
        runs = list(csv.DictReader(f))
    sensitivity = json.loads((directory / 'compute-cost-sensitivity.json').read_text())
    embedding = json.loads((directory / 'embedding-config.json').read_text())
    nn = next(r for r in primary if r['method'] == 'nearest_neighbor' and r['execution'] == 'score_routing')
    return dict(directory=directory, full=full, summaries=summaries, primary=primary,
                runs=runs, sensitivity=sensitivity, embedding=embedding, nn=nn)


def plot(pools):
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.9))
    positions = np.arange(2)
    axes[0].axhline(100, color='#64748b', linestyle='--', linewidth=1, label='Full scan')
    for j, (key, label) in enumerate(LABELS.items()):
        values = [next(r for r in p['primary'] if (r['method'], r['execution']) == key) for p in pools]
        means = [r['mean_api_cost_cny'] / p['full']['total_known_cached_cost_cny'] * 100 for p, r in zip(pools, values)]
        x = positions + (j - 1.5) * .18
        axes[0].bar(x, means, width=.16, label=label.replace(' LR ', ' ').replace(' + audit', ''), color=COLORS[j])
        for k, (p, r) in enumerate(zip(pools, values)):
            denominator = p['full']['total_known_cached_cost_cny']
            errors = [[max(0, r['mean_api_cost_cny'] - r['min_api_cost_cny']) / denominator * 100],
                      [max(0, r['max_api_cost_cny'] - r['mean_api_cost_cny']) / denominator * 100]]
            axes[0].errorbar(x[k], means[k], yerr=errors, color='#334155', capsize=2, fmt='none')
            axes[0].text(x[k], means[k] + 2, f'{means[k]:.1f}', ha='center', fontsize=8)
    axes[0].set(xticks=positions, xticklabels=['10k nested control', '50k pool'], ylim=(0, 139),
                ylabel='API cost / same-pool full scan (%)', title='Fixed budget 1,000; fixed gate 0.030')
    axes[0].legend(frameon=False, ncol=2, fontsize=8, loc='upper right')
    bottom = np.zeros(2)
    for stage, color in [('training', '#64748b'), ('routing', '#60a5fa'), ('audit', '#fbbf24'), ('fallback', '#ef4444')]:
        values = np.array([p['nn']['mean_' + stage + '_labels'] / p['full']['n'] * 100 for p in pools])
        if values.any():
            axes[1].bar(positions, values, width=.5, bottom=bottom, color=color, label=stage.capitalize())
        bottom += values
    for i, p in enumerate(pools):
        axes[1].text(i, bottom[i] + 2, f"{p['nn']['mean_unique_oracle_labels']:,.0f} / {p['full']['n']:,} rows", ha='center', fontsize=10)
    axes[1].set(xticks=positions, xticklabels=['10k nested control', '50k pool'], ylim=(0, 110),
                ylabel='Rows sent to DeepSeek (%)', title='NN gate .030: where oracle calls are spent')
    axes[1].legend(frameon=False, ncol=2, loc='upper right', fontsize=9)
    for ax in axes:
        ax.grid(axis='y', alpha=.15); ax.set_axisbelow(True)
    fig.suptitle('DBpedia film: scale comparison at 1% reference prevalence', fontsize=14)
    fig.text(.5, .025, 'Each policy: 5 trained models x 20 audit draws; bars = mean, whiskers = observed range (not confidence intervals).\n'
             '10k is nested inside 50k; one new pool, dependent comparisons. API-only costs; local compute shown separately.',
             ha='center', fontsize=9, color='#475569')
    fig.tight_layout(rect=[0, .105, 1, .95])
    fig.savefig(DEST / 'scale-query-comparison.png', dpi=180)
    fig.savefig(DEST / 'scale-query-comparison.pdf')


def finish_report(lines, pools, rel, invocations, attempts, failures, parse_failures, known_spend):
    full = pools[1]['full']
    lines += ['', '## Local compute与conditional payoff', '',
              'API-only savings不等于已经测得end-to-end monetary savings。以下只计量embedding load+compute、sampler、LR fit+predict、routing construction、audit本机active时间；warm假设已存在embeddings，cold另计本轮独立测得的embeddings。API waiting /reserved-machine time、storage、process startup、baseline client CPU及其他未测overhead未包含。', '',
              '| N | NN warm active time | NN cold active time | API margin | Cold break-even rate | Warm break-even rate |',
              '| ---: | ---: | ---: | ---: | ---: | ---: |']
    for p in pools:
        item = next(r for r in p['sensitivity'] if r['method'] == 'nearest_neighbor' and r['execution'] == 'score_routing')
        lines.append(f"| {p['full']['n']:,} | {item['measured_warm_compute_seconds']:.4f}s | {item['measured_cold_compute_seconds']:.4f}s | ¥{item['api_margin_cny']:.6f} | ¥{item['cold_active_compute_rate_at_break_even_cny_per_hour']:.2f}/hour | ¥{item['warm_active_compute_rate_at_break_even_cny_per_hour']:.2f}/hour |")
    lines += ['', 'Break-even rate按API margin ÷ measured active time换算。它是假设所有已测phase按同一active-compute rate计价、且未测overhead为零时的conditional上限，不是cloud vendor quote或实际账单。未测overhead会进一步消耗margin。它也不是按N估计出的精确break-even point。', '',
              '| N | Hypothetical active rate | NN cold API + measured compute | NN warm API + measured compute | Full-scan API reference |',
              '| ---: | ---: | ---: | ---: | ---: |']
    for p in pools:
        item = next(r for r in p['sensitivity'] if r['method'] == 'nearest_neighbor' and r['execution'] == 'score_routing')
        for scenario in item['hypothetical_rate_scenarios']:
            lines.append(f"| {p['full']['n']:,} | ¥{scenario['rate_cny_per_hour']}/hour | ¥{scenario['cold_api_plus_measured_compute_cny']:.6f} | ¥{scenario['warm_api_plus_measured_compute_cny']:.6f} | ¥{p['full']['total_known_cached_cost_cny']:.6f} |")
    lines += ['', '## 本次真实研究支出', '',
              f"50,000个unique成功responses，共{attempts:,}次request attempts；HTTP/connection failures={failures}，parse failures={parse_failures}。成功usage按中国区价格计算为¥{known_spend:.6f}。" + ('失败请求实际billing未知。' if failures else '本次没有失败请求。'), '',
              f"Input tokens={full['usage']['prompt_tokens']:,}，output tokens={full['usage']['completion_tokens']:,}，prefix-cache-hit input={full['usage']['prompt_cache_hit_tokens']:,}；response models={', '.join(full['response_models'])}。", '',
              f"本次scan使用128 workers，live invocation wall time累计{sum(r['wall_seconds'] for r in invocations):.2f}s。10k control直接复用这50k中对应rows的真实responses，840次policy replay没有新增API调用；不能把所有logical policy costs加到真实支出上。", '',
              '价格核对来源：[DeepSeek中国区官方pricing](https://api-docs.deepseek.com/zh-cn/quick_start/pricing/)。按response usage与timestamp计算，不是账户invoice。10k没有单独live scan，policy replay也没有测live API latency；不要用这些数推断10k→50k的latency scaling。', '',
              '## Original-five diagnostic，单独报告', '',
              '| N | Policy | Runs | Mean API cost | Mean precision | Mean recall |',
              '| ---: | --- | ---: | ---: | ---: | ---: |']
    for p in pools:
        for r in p['summaries']:
            if r['audit_group'] == 'original':
                lines.append(f"| {p['full']['n']:,} | {LABELS[r['method'],r['execution']]} | {r['runs']} | ¥{r['mean_api_cost_cny']:.6f} | {r['mean_final_reference_precision']:.2%} | {r['mean_final_reference_recall']:.2%} |")
    lines += ['', '主要判断使用预先声明的100次audit summary，不选择更有利的single seed或original-five值。', '',
              '## Evidence boundary与下一项实验', '',
              '本轮支持对同一DBpedia film /1% /固定training1000 /threshold0.030 /固定audit条件下两个sizes的observed payoff comparison。它没有验证其他predicates、Toxic Conversations、Jigsaw、更rare的0.1% setting、Jev comparator、其他audit方法或完整cloud billing；不能宣称精确找到普适break-even boundary。', '',
              '下一项最直接的检查是预先固定一个0.1% pool的protocol，比较rare程度变化是否消耗API savings。它应与继续扩展其他datasets、接入teammate Jev一起构成后续实验；本轮未启动这些额外付费scans。', '',
              '## Artifacts与reproduction', '',
              f'- [Frozen protocol]({rel}plan.json)、[frozen hashes]({rel}frozen-before-scan.json)、[independent verification]({rel}verification.json)。',
              f'- [10k policy summary]({rel}10k/policy-summary.csv)、[50k policy summary]({rel}50k/policy-summary.csv)。',
              f'- [10k全部420次runs]({rel}10k/policy-runs.csv)、[50k全部420次runs]({rel}50k/policy-runs.csv)。',
              f'- [50k full-scan summary]({rel}50k/full-scan-summary.json)、[10k active-compute sensitivity]({rel}10k/compute-cost-sensitivity.json)、[50k active-compute sensitivity]({rel}50k/compute-cost-sensitivity.json)。',
              '- `scale_query.py prepare/embed/scan` → `evaluate_scale_query.py` → `verify_scale_query.py` → `report_scale_query.py`。50k raw cache、stage masks、training trajectories和audit looks均保留。Credentials没有写入artifacts。', '']
    (ROOT / 'scale-query-report.md').write_text('\n'.join(lines))
    print('Scale report and PNG/PDF written.', flush=True)


def main():
    pools = [read_pool(SMALL), read_pool(LARGE)]
    assert json.loads((DEST / 'verification.json').read_text())['policy_runs_verified'] == 840
    plot(pools)
    rel = 'artifacts/' + DEST.name + '/'
    large = pools[1]; full = large['full']; nn = large['nn']
    invocations = [json.loads(p.read_text()) for p in DEST.glob('live-invocation-*.json')]
    attempts = sum(r['ledger_this_invocation']['new_requests'] for r in invocations)
    failures = sum(r['ledger_this_invocation']['http_failures'] for r in invocations)
    parse_failures = sum(r['ledger_this_invocation']['parse_failures'] for r in invocations)
    known_spend = sum(r['ledger_this_invocation']['known_new_cost_cny'] for r in invocations)
    lines = ['# Scale confirmation：固定threshold0.030，10k与50k对比', '',
             '日期：2026-12-08。已完成真实50k DeepSeek non-thinking scan，两个预设sizes的20个LR fits、840次policy replay与逐条provenance检查。', '',
             f"**50k主candidate：NN gate0.030，mean API cost ¥{nn['mean_api_cost_cny']:.6f}，Full scan ¥{full['total_known_cached_cost_cny']:.6f}，API savings {nn['mean_api_savings_fraction']:.2%}；reference quality targets通过{nn['reference_quality_pass_count']}/{nn['runs']}次。**", '',
             '## 本轮回答的问题', '',
             'Training budget固定1000、reference prevalence固定1%、routing threshold固定0.030、embeddings /LR /audit不变，增加pool size后，完整policy需要支付的oracle labels和API cost如何变化？', '',
             '原official-test split中剩余untouched rows不足以构建50k /1% pool。因此本轮从unused train rows构造50k /500 reference films，再在看到任何新oracle answers之前分层抽取其中10k /100 films作为matched control。两个sizes具有相同source split和预设negative-class mixture。', '',
             '新50k与此前使用的40,100条records无row ID、normalized full text或normalized title重复；50k内部也按这三种规则去重。10k属于50k，二者不是independent replications。它们使用相同seed编号，但不同N的random permutations并不代表完全相同training rows。', '',
             '每个size分别重新获取training labels、训练5个Random LR和5个NN LR。两种sampler均有direct score0.5与routing gate0.030两种execution，接入相同audit；primary每种policy为5个models ×20 audit draws。所有失败、one-class和census runs都保留。没有在新pool上重新选择threshold、C、training budget或sampler。', '',
             '## 主要结果', '',
             '| N | Policy | Mean API cost | API savings | Mean precision | Mean recall | Reference target passes | Audit passes | Census |',
             '| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for p in pools:
        f = p['full']; n = f['n']
        lines.append(f"| {n:,} | Full DeepSeek scan | ¥{f['total_known_cached_cost_cny']:.6f} | 0% | {f['precision']:.2%} | {f['recall']:.2%} | {int(f['precision']>=.9 and f['recall']>=.9)}/1 | — | 1/1 |")
        for r in p['primary']:
            lines.append(f"| {n:,} | {LABELS[r['method'],r['execution']]} | ¥{r['mean_api_cost_cny']:.6f} | {r['mean_api_savings_fraction']:.2%} | {r['mean_final_reference_precision']:.2%} | {r['mean_final_reference_recall']:.2%} | {r['reference_quality_pass_count']}/{r['runs']} | {r['audit_pass_count']}/{r['runs']} | {r['census_count']}/{r['runs']} |")
    lines += ['', '这些precision /recall属于完整pipeline，包含training answers、routing、audit corrections和可能的fallback，不是standalone LR accuracy。Audit以DeepSeek为oracle；dataset reference labels独立评估最终quality。Census表示所有rows都被oracle处理，API层面没有savings。100次replay只有5个models，不是100个independent queries。', '',
              '**本轮最重要的三个observations：**', '',
              '- 50k上Random与NN的direct-proxy policies均达到census；接入固定gate0.030后，两者都有明显API savings。因此本轮payoff不仅依赖discovery，还依赖execution policy。',
              '- 50k上NN training平均找到212个oracle positives，Random为10.2个；但NN比Random的API savings只高约1.05 percentage points，约¥0.094/query。Positive yield不是cost payoff的替代指标。',
              '- 10k control上NN savings为26.27%，Random为29.45%；NN没有赢过Random。此前独立fresh10k pool的NN savings43.22%也未在这个control重复到同一数值。固定policy在新pool仍有savings，但幅度与方法ranking依赖pool。', '',
              f'![Scale comparison]({rel}scale-query-comparison.png)', '',
              '## NN gate0.030：cost来自哪里', '',
              '| N | Training rows / cost | Routing rows / cost | Audit rows / cost | Fallback rows / cost | Total oracle rows | API margin |',
              '| ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for p in pools:
        r = p['nn']; f = p['full']
        cells = [f"{r['mean_'+stage+'_labels']:.1f} / ¥{r['mean_'+stage+'_cost_cny']:.4f}" for stage in ['training', 'routing', 'audit', 'fallback']]
        lines.append(f"| {f['n']:,} | {' | '.join(cells)} | {r['mean_unique_oracle_labels']:.1f} | ¥{f['total_known_cached_cost_cny']-r['mean_api_cost_cny']:.6f} |")
    lines.append('')
    for p in pools:
        r = p['nn']; f = p['full']
        lines.append(f"N={f['n']:,}：audit在5% /20% /50% /80% /100% checkpoints停止次数为" + ' /'.join(str(r[f'stops_at_{fraction:g}']) for fraction in [.05,.2,.5,.8,1.]) + f"；precision range {r['min_final_reference_precision']:.2%}–{r['max_final_reference_precision']:.2%}，recall range {r['min_final_reference_recall']:.2%}–{r['max_final_reference_recall']:.2%}。")
        lines.append('')
    lines += ['', 'Audit是在unknown strata上抽样，因此“20% checkpoint”不是总N的20%。API margin是Full scan减去policy API cost，尚需覆盖local overhead。较大N的变化同时包含固定training1000占比下降、NN可找到的positive数量变化以及audit统计证据变化；不能仅凭这两个points将全部变化归因于其中一个机制。', '',
              '## 每个model的discovery结果', '',
              '| N | Sampler | Seed | Training positives /1000 | Mean oracle rows | Mean API cost | Reference passes /20 |',
              '| ---: | --- | ---: | ---: | ---: | ---: | ---: |']
    for p in pools:
        for method in ['random', 'nearest_neighbor']:
            for seed in SEEDS:
                rs = [r for r in p['runs'] if r['method'] == method and r['execution'] == 'score_routing' and int(r['model_seed']) == seed and r['audit_group'] == 'primary_repeated']
                avg = lambda name: np.mean([float(r[name]) for r in rs])
                lines.append(f"| {p['full']['n']:,} | {method} | {seed} | {rs[0]['training_positives']} | {avg('unique_oracle_labels'):.1f} | ¥{avg('api_cost_cny'):.6f} | {sum(r['reference_quality_pass']=='True' for r in rs)}/20 |")
    finish_report(lines, pools, rel, invocations, attempts, failures, parse_failures, known_spend)


if __name__ == '__main__':
    main()
