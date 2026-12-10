"""Report unchanged-policy rarity sensitivity; distinguish savings from feasibility."""
import csv
import json

import numpy as np

from report_scale_query import read_pool, LABELS, plt
from rarity_query import DEST, SMALL, LARGE, PARENT, ROOT


def plot(old, new):
    pools = [old[0], new[0], old[1], new[1]]
    names = ['10k / 1%', '10k / 0.1%', '50k / 1%', '50k / 0.1%']
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.8))
    x = np.arange(4)
    for j, method in enumerate(['random', 'nearest_neighbor']):
        rows = [next(r for r in p['primary'] if r['method'] == method and r['execution'] == 'score_routing') for p in pools]
        savings = [r['mean_api_savings_fraction'] * 100 for r in rows]
        precision = [r['mean_final_reference_precision'] * 100 for r in rows]
        positions = x + (j - .5) * .3
        color = ['#60a5fa', '#059669'][j]
        for ax, values in [(axes[0], savings), (axes[1], precision)]:
            bars = ax.bar(positions, values, width=.27, color=color, label=['Random gate .030', 'NN gate .030'][j])
            for bar, row, value in zip(bars, rows, values):
                if row['reference_quality_pass_count'] < row['runs']:
                    bar.set_hatch('///'); bar.set_edgecolor('#475569')
                ax.text(bar.get_x() + bar.get_width() / 2, max(0., value) + 1.5, f'{value:.1f}', ha='center', fontsize=9)
    axes[0].set(ylabel='Mean API savings vs same-pool full scan (%)', ylim=(0, 100), title='Lower API cost alone does not establish payoff')
    axes[1].plot(x, [p['full']['precision'] * 100 for p in pools], color='#475569', marker='o', linestyle='--', label='Full-scan precision')
    axes[1].axhline(90, color='#dc2626', linestyle=':', label='90% target')
    axes[1].set(ylabel='Mean precision against dataset reference (%)', ylim=(0, 115), title='Does quality still meet the fixed target?')
    for ax in axes:
        ax.set_xticks(x, names); ax.grid(axis='y', alpha=.15); ax.set_axisbelow(True)
        ax.legend(frameon=False, fontsize=8, loc='upper left', ncol=2)
    fig.suptitle('DBpedia film: fixed budget 1,000 / gate .030 / same audit', fontsize=14)
    fig.text(.5, .025, 'Hatched bars: not all runs meet BOTH reference precision and recall targets. 5 model seeds x20 audit draws per policy.\n'
             'Controlled prevalence comparison:99.1% row overlap at each N; nested10k/50k. API-only costs, not independent confirmations.',
             ha='center', fontsize=9, color='#475569')
    fig.tight_layout(rect=[0, .10, 1, .95])
    fig.savefig(DEST / 'rarity-query-comparison.png', dpi=180)
    fig.savefig(DEST / 'rarity-query-comparison.pdf')


def finish(lines, old, new, rel):
    lines += ['', '## 为什么API savings消失', '',
              '本轮所有可训练的gate0.030 policies，其pre-audit oracle-relative recall都低于90%。这意味着对当前frozen output而言，即使audit看到全部labels，也无法证明它满足90% recall；并非只因confidence bounds偏保守。Audit到100%后完成oracle corrections，final output回到Full scan，savings归零。另有one-class training runs直接full fallback。', '',
              '| N | Sampler | Seed | Training oracle positives | Pre-audit oracle recall | Initially skipped oracle positives | Routing rows | Audit rows | Fallback additional rows |',
              '| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    fits = 0; one_class = 0
    for p in new:
        meta = json.loads((p['directory'] / 'evaluation-meta.json').read_text()); fits += meta['model_fits']
        with (p['directory'] / 'trained-models.csv').open(encoding='utf-8-sig') as f:
            models = list(csv.DictReader(f))
        one_class += sum(r['one_class'] == 'True' for r in models)
        for r in p['runs']:
            if r['execution'] != 'score_routing' or r['audit_group'] != 'original':
                continue
            pre = f"{float(r['pre_oracle_recall']):.2%}" if r['pre_oracle_recall'] else 'undefined: one class'
            missed = r['pre_skipped_oracle_positives'] or '—'
            lines.append(f"| {p['full']['n']:,} | {r['method']} | {r['model_seed']} | {r['training_positives']} | {pre} | {missed} | {r['routing_labels']} | {r['audit_labels']} | {r['fallback_labels']} |")
    lines += ['', f'共有20条training trajectories，实际LR fits={fits}，one-class不能训练={one_class}。上表使用original audit draw展示逐seed来源；本轮所有primary /original draws均census，不存在挑最好audit draw的savings。', '',
              'One-class之前已花费training1000，随后fallback剩余9000 /49000。其余trained runs的audit已检查全部remaining rows，因此fallback flag=true时，additional fallback labels可以是0；这不表示避免了Full scan，必须看unique oracle labels是否等于N。', '',
              '## 第二个独立问题：oracle本身的reference quality', '',
              '| N | Prevalence | Full-scan TP | FP | FN | Reference precision | Reference recall |',
              '| ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for before, after in zip(old, new):
        for prevalence, p in [(1., before), (.1, after)]:
            f = p['full']; c = f['confusion_matrix']
            lines.append(f"| {f['n']:,} | {prevalence:g}% | {c['tp']} | {c['fp']} | {c['fn']} | {f['precision']:.2%} | {f['recall']:.2%} |")
    lines += ['', '在50k，1%时有498 TP /18 FP；改为0.1%后只有50 TP，仍有18 FP，所以precision=50/(50+18)=73.53%。10k同样从99 TP /6 FP变成10 TP /6 FP，precision=62.5%。这次450条新增negatives没有增加FP，precision下降来自true matches更少而原FP仍在。', '',
              '这里的FP是相对DBpedia reference labels的disagreement，不能未经adjudication就断言每条都没有semantic ambiguity。当前oracle-relative audit只检查与DeepSeek答案是否一致，不能把DeepSeek自身的reference disagreements修正为gold答案。因而full fallback也不再保证reference precision≥90%。', '',
              '这两个问题应分别报告：proxy漏掉太多oracle positives导致census；oracle本身的reference precision不足导致最终quality infeasible。不能只增加training budget或降低threshold，就宣称已经解决两者。', '',
              '## Costs与真实新增支出', '',
              '| N | NN training API | Routing API | Audit API | Fallback API | Nominal total API | Cold measured active time |',
              '| ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for p in new:
        r = p['nn']; sensitivity = next(i for i in p['sensitivity'] if i['method'] == 'nearest_neighbor' and i['execution'] == 'score_routing')
        costs = [f"¥{r['mean_'+stage+'_cost_cny']:.6f}" for stage in ['training', 'routing', 'audit', 'fallback']]
        lines.append(f"| {p['full']['n']:,} | {' | '.join(costs)} | ¥{r['mean_api_cost_cny']:.6f} | {sensitivity['measured_cold_compute_seconds']:.3f}s |")
    invocations = [json.loads(path.read_text()) for path in DEST.glob('live-invocation-*.json')]
    calls = sum(i['ledger_this_invocation']['new_requests'] for i in invocations)
    failures = sum(i['ledger_this_invocation']['http_failures'] for i in invocations)
    spend = sum(i['ledger_this_invocation']['known_new_cost_cny'] for i in invocations)
    lines += ['', f'实际新增{calls}次requests，HTTP/connection failures={failures}，成功usage valuation=¥{spend:.6f}。49,550条旧responses通过cache-index引用，450条新responses单独保存；10k属于50k，无重复收费。840次policy replay和verification不调用API。', '',
              'Deployment logical costs仍按每个policy实际需要的unique labels /tokens计算，不能因为研究阶段复用cache而记为免费。价格继续采用同日核对的[DeepSeek中国区官方pricing](https://api-docs.deepseek.com/zh-cn/quick_start/pricing/)，按response timestamp /usage计算，不是账户invoice。', '',
              '本轮每个policy都census，API margin为0；额外proxy local compute没有API savings可供抵消。Cold /warm active timings与hypothetical monetary sensitivity保留在artifacts中，但没有实际hardware bill，也没有测policy live API latency；不把hypothetical rate当cloud报价。Reference quality本身也未达标，因此当前没有quality-constrained payoff。', '',
              '## Original-five与局限', '',
              'Original-five和primary100/policy的cost /final quality结论相同：所有runs都census，API savings=0，reference precision不达标。完整逐run records仍保留，避免将census理解成只存在少数失败seeds。', '',
              '这只能说明本次controlled0.1% pool、固定training1000 /gate0.030 /oracle /audit的结果，不能推断所有0.1% tasks或所有proxy方法都失败。1%与0.1%在同一N有99.1% overlap，两个sizes又是nested；这些相关结果不能当独立replications或用于精确定位break-even prevalence。', '',
              '后续若改变threshold、training budget、discovery或oracle，需要单独记录新的development experiment并保留当前negative result。当前实验没有加入simulated human curation；历史human-curation diagnostic由Codex代替人阅读挑选，不是DeepSeek-based selector，也不是真实human-participant study。', '',
              '## Artifacts与reproduction', '',
              f'- [Protocol]({rel}plan.json)、[frozen files]({rel}frozen-before-evaluation.json)、[verification]({rel}verification.json)。',
              f'- [10k全部runs]({rel}10k/policy-runs.csv)、[50k全部runs]({rel}50k/policy-runs.csv)、[cache provenance index]({rel}cache-index.jsonl)。',
              f'- [10k summary]({rel}10k/policy-summary.csv)、[50k summary]({rel}50k/policy-summary.csv)、[450条新增scan]({rel}supplemental-scan-summary.json)。',
              '- `rarity_query.py prepare/embed/freeze/scan/evaluate` → `verify_rarity_query.py` → `report_rarity_query.py`。已有完整cache时scan不会新增调用；evaluate /verify /report始终只读cache。旧1% artifacts与其frozen source保持不变。', '']
    (ROOT / 'rarity-query-report.md').write_text('\n'.join(lines))
    print('Rarity report and PNG/PDF saved.', flush=True)


def main():
    verification = json.loads((DEST / 'verification.json').read_text())
    assert verification['policy_runs_verified'] == 840
    old = [read_pool(PARENT / name) for name in ['10k', '50k']]
    new = [read_pool(SMALL), read_pool(LARGE)]
    plot(old, new)
    rel = 'artifacts/' + DEST.name + '/'
    lines = ['# 0.1% positives：固定policy的rarity sensitivity', '',
             '日期：2026-12-08。完成10k /50k的0.1% comparison；只新增450条DeepSeek labels，其余复用同一request configuration的真实responses。', '',
             '## 核心问题与本轮结论', '',
             '只将reference prevalence从1%降至0.1%，N、training budget1000、samplers、embeddings、LR C10、routing threshold0.030、audit与quality targets保持不变，原来的API savings是否还能保留，而且是否仍满足precision /recall≥90%？', '']
    for p in new:
        f = p['full']; r = p['nn']
        lines.append(f"- N={f['n']:,}：NN gate nominal API savings={r['mean_api_savings_fraction']:.2%}，mean precision={r['mean_final_reference_precision']:.2%}、recall={r['mean_final_reference_recall']:.2%}，reference targets通过{r['reference_quality_pass_count']}/{r['runs']}；Full scan precision={f['precision']:.2%}、recall={f['recall']:.2%}。")
    lines += ['', '**Quality-constrained payoff要求cost和quality同时成立。** 某方法即使便宜，只要未达到reference quality targets，就不能计为与达标方案等价的savings。本轮未为挽救结果更换oracle、prompt、threshold、training budget或audit。', '',
              '## 如何只改变prevalence', '',
              '保留原1% pool所有negatives，从原positives中按固定seed随机保留10 /50条films；被移除的90 /450条film slots用新non-films替换，其余records和位置保持不变。每个size有99.1%相同records；negative-class mixture按原规则保持均匀。新的450条non-films来自同一train parquet，并排除此前90,100条records的row ID、normalized title和full-text重复。', '',
              '新的10k仍是新的50k的subset。Pool builder使用dataset classes控制prevalence；sampler只在选择record后获得DeepSeek label。选择replacement时没有读取DeepSeek response内容。既有1%结果已经被查看，因此本轮是dependent controlled sensitivity，不是新的independent confirmation。', '',
              'Selection seed=2026120806；同一training seeds11 /23 /37 /53 /71。每个policy5个training seeds ×20 audit draws为primary，original-five另列；两sizes共840 runs。One-class runs也完整保留并按原规则full fallback，不能重新抽seed直到训练成功。', '',
              '## 0.1%主要结果', '',
              '| N | Policy | Mean API cost | Nominal API savings | Mean precision | Mean recall | Reference passes | Final oracle-relative passes | Census |',
              '| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for p in new:
        f = p['full']; n = f['n']
        lines.append(f"| {n:,} | Full DeepSeek scan | ¥{f['total_known_cached_cost_cny']:.6f} | 0% | {f['precision']:.2%} | {f['recall']:.2%} | {int(f['reference_quality_feasible'])}/1 | 1/1 | 1/1 |")
        for r in p['primary']:
            lines.append(f"| {n:,} | {LABELS[r['method'],r['execution']]} | ¥{r['mean_api_cost_cny']:.6f} | {r['mean_api_savings_fraction']:.2%} | {r['mean_final_reference_precision']:.2%} | {r['mean_final_reference_recall']:.2%} | {r['reference_quality_pass_count']}/{r['runs']} | {r['oracle_quality_pass_count']}/{r['runs']} | {r['census_count']}/{r['runs']} |")
    lines += ['', 'Final metrics是完整pipeline的mean，包含paid training answers、routing、audit corrections及fallback。Final oracle-relative passes统计最终output是否与DeepSeek足够一致，不是audit acceptance；本轮audit acceptance全部为0，fallback /census后才得到与Full scan相同的最终output。Audit检查针对DeepSeek answers，不能代替dataset reference evaluation；Full scan相对自己通过是定义使然。', '',
              f'![Rarity comparison]({rel}rarity-query-comparison.png)', '',
              '## 与1%相比：同一N、同一policy', '',
              '| N | Prevalence | Policy | Mean API cost | Nominal API savings | Reference passes | Mean oracle rows |',
              '| ---: | ---: | --- | ---: | ---: | ---: | ---: |']
    for before, after in zip(old, new):
        for prevalence, p in [(1., before), (.1, after)]:
            for r in p['primary']:
                if r['execution'] == 'score_routing':
                    lines.append(f"| {p['full']['n']:,} | {prevalence:g}% | {r['method']} gate0.030 | ¥{r['mean_api_cost_cny']:.6f} | {r['mean_api_savings_fraction']:.2%} | {r['reference_quality_pass_count']}/{r['runs']} | {r['mean_unique_oracle_labels']:.1f} |")
    finish(lines, old, new, rel)


if __name__ == '__main__':
    main()
