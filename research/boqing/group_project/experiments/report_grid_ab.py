"""Summarize prevalence and fixed-policy discovery A/B, including failed cells."""
import csv
import json
import os

os.environ.setdefault('MPLCONFIGDIR', '/private/tmp/de-grid-ab-mpl')
os.environ.setdefault('XDG_CACHE_HOME', '/private/tmp/de-grid-ab-cache')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from grid_ab import DEST, ROOT, LEVELS

METHODS = ['random', 'nearest_neighbor', 'query_guided']
NAMES = {'random': 'Random', 'nearest_neighbor': 'NN', 'query_guided': 'Query-guided'}
COLORS = {'random': '#60a5fa', 'nearest_neighbor': '#059669', 'query_guided': '#a855f7'}


def collect():
    settings = json.loads((DEST / 'settings.json').read_text()); summaries = []; runs = []; full = []
    for setting in settings:
        f = json.loads((ROOT / setting['main_results_directory'] / 'full-scan-summary.json').read_text())
        full.append({**setting, **f})
        for result_dir in [ROOT / setting['main_results_directory'], ROOT / setting['query_guided_directory']]:
            rows = json.loads((result_dir / 'policy-summary.json').read_text())
            for r in rows:
                summaries.append({**setting, **r, 'result_directory': str(result_dir.relative_to(ROOT))})
            with (result_dir / 'policy-runs.csv').open(encoding='utf-8-sig') as source:
                runs.extend({**setting, **r, 'result_directory': str(result_dir.relative_to(ROOT))} for r in csv.DictReader(source))
    assert len(runs) == 6300 and len(summaries) == 120
    return settings, summaries, runs, full


def plot(summaries, full):
    primary = [r for r in summaries if r['audit_group'] == 'primary_repeated' and r['execution'] == 'score_routing']
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9))
    x = np.arange(len(LEVELS)); ticklabels = [f'{p*100:g}%' for _, p in LEVELS]
    for col, n in enumerate([10000, 50000]):
        for method in METHODS:
            rows = [next(r for r in primary if r['n'] == n and r['method'] == method and r['prevalence'] == p) for _, p in LEVELS]
            axes[0, col].plot(x, [r['mean_api_savings_fraction'] * 100 for r in rows], color=COLORS[method], marker='o', label=NAMES[method])
            axes[1, col].plot(x, [r['mean_final_reference_precision'] * 100 for r in rows], color=COLORS[method], marker='o', label=NAMES[method])
            for i, r in enumerate(rows):
                if r['reference_quality_pass_count'] < r['runs']:
                    axes[0, col].scatter(i, r['mean_api_savings_fraction'] * 100, marker='x', color='#dc2626', s=70, zorder=5)
        f = [next(r for r in full if r['n'] == n and r['prevalence'] == p) for _, p in LEVELS]
        axes[1, col].plot(x, [r['precision'] * 100 for r in f], color='#64748b', linestyle='--', label='Full scan')
        axes[1, col].axhline(90, color='#dc2626', linestyle=':', linewidth=1)
        axes[0, col].set(title=f'{n:,} rows: nominal API savings', ylabel='API savings (%)', ylim=(-5, 100))
        axes[1, col].set(title=f'{n:,} rows: reference precision', ylabel='Precision (%)', ylim=(0, 108))
        for row in range(2):
            axes[row, col].set_xticks(x, ticklabels); axes[row, col].set_xlabel('Reference prevalence (categorical tested levels)')
            axes[row, col].grid(alpha=.15); axes[row, col].legend(frameon=False, fontsize=9, ncol=2)
    fig.suptitle('Rare-positive grid and discovery A/B: budget1,000 / gate .030 / same audit', fontsize=14)
    fig.text(.5, .02, 'Red x: not all runs meet BOTH reference precision and recall targets; nominal savings are not automatically feasible payoff.\n'
             '5 training seeds x20 audit draws/cell. Dependent pools; lines connect tested categories, not estimated break-even thresholds. API-only.',
             ha='center', fontsize=9, color='#475569')
    fig.tight_layout(rect=[0, .08, 1, .95])
    fig.savefig(DEST / 'prevalence-discovery-ab.png', dpi=180)
    fig.savefig(DEST / 'prevalence-discovery-ab.pdf')


def main():
    verification = json.loads((DEST / 'verification.json').read_text()); assert verification['new_policy_runs_verified'] == 4620
    settings, summary, runs, full = collect(); plot(summary, full)
    primary = [r for r in summary if r['audit_group'] == 'primary_repeated' and r['execution'] == 'score_routing']
    rel = 'artifacts/' + DEST.name + '/'
    lines = ['# Rare positives：prevalence curve与discovery A/B', '',
             '本轮新增0.5% /0.2% /0.05%各10k /50k setting；原1% /0.1%的Random /NN结果直接引用。Query-guided在全部10个settings补上相同budget /routing /audit对照。', '',
             f"新增4620次policy replay和110条training trajectories：实际LR fits={verification['new_LR_fits']}，one-class failures={verification['new_one_class_failures']}；合并旧1680次results，共6300个unique policy cells。所有failures保留。", '',
             '## Experiment A：prevalence与payoff', '',
             'N保持10k /50k；reference prevalence依次为1%、0.5%、0.2%、0.1%、0.05%。固定training1000、initial100、batch10、20% exploration、MiniLM、balanced LR C10、routing threshold0.030与原audit，precision /recall targets仍各90%。这里的prevalence来自dataset reference，DeepSeek yes rate可以不同。', '',
             '下面是完整pipeline的mean。只有reference precision /recall都达标的runs，才具备quality-constrained payoff的前提。低cost但quality失败的cell不计winner；100次replay是5个training seeds各20个audit draws，不是100个独立queries。', '',
             '| N | Prevalence | Sampler | Mean API cost | Nominal savings | Mean precision | Mean recall | Reference passes | Census |',
             '| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for setting in settings:
        for method in METHODS:
            r = next(r for r in primary if r['key'] == setting['key'] and r['method'] == method)
            lines.append(f"| {r['n']:,} | {r['prevalence']:.2%} | {NAMES[method]} | ¥{r['mean_api_cost_cny']:.6f} | {r['mean_api_savings_fraction']:.2%} | {r['mean_final_reference_precision']:.2%} | {r['mean_final_reference_recall']:.2%} | {r['reference_quality_pass_count']}/{r['runs']} | {r['census_count']}/{r['runs']} |")
    lines += ['', f'![Prevalence and discovery comparison]({rel}prevalence-discovery-ab.png)', '',
              '## Experiment B：Query-guided与NN的paired comparison', '',
              '沿用原8句film /hard-negative descriptions和原query embeddings，每batch4个film-query candidates、4个hard-negative-query candidates、2个random，diversity penalty0.15。Samplers共享相同initial100和training budget；new query descriptions、AI/human curation、per-method threshold tuning都未加入。', '',
              '表中delta=Query-guided API cost减NN API cost，负数表示Query-guided的API cost更低。Paired-seed wins先对同一个training seed的20次audit取均值再比较；不把100个相关audit draws当独立statistical samples。没有做显著性或population最优声明。', '',
              '| N | Prevalence | Mean API delta QG−NN | QG lower-cost seeds /5 | QG reference passes | NN reference passes | Interpretation |',
              '| ---: | ---: | ---: | ---: | ---: | ---: | --- |']
    paired = []
    for setting in settings:
        q = next(r for r in primary if r['key'] == setting['key'] and r['method'] == 'query_guided')
        nn = next(r for r in primary if r['key'] == setting['key'] and r['method'] == 'nearest_neighbor')
        wins = 0; deltas = []
        for seed in [11, 23, 37, 53, 71]:
            avg = lambda method: np.mean([float(r['api_cost_cny']) for r in runs if r['key'] == setting['key'] and r['method'] == method and r['execution'] == 'score_routing' and r['audit_group'] == 'primary_repeated' and int(r['model_seed']) == seed])
            delta = float(avg('query_guided') - avg('nearest_neighbor')); wins += delta < -1e-10; deltas.append(delta)
        delta = q['mean_api_cost_cny'] - nn['mean_api_cost_cny']
        interpretation = 'Both all-runs feasible; compare API costs' if q['reference_quality_pass_count'] == nn['reference_quality_pass_count'] == 100 else 'At least one method has reference-quality failures'
        lines.append(f"| {setting['n']:,} | {setting['prevalence']:.2%} | ¥{delta:+.6f} | {wins}/5 | {q['reference_quality_pass_count']}/100 | {nn['reference_quality_pass_count']}/100 | {interpretation} |")
        paired.append({**setting, 'mean_QG_minus_NN_API_cost_cny': delta, 'paired_seed_deltas': deltas,
                       'QG_lower_cost_seed_count': wins, 'QG_reference_passes': q['reference_quality_pass_count'],
                       'NN_reference_passes': nn['reference_quality_pass_count']})
    ssave(DEST / 'paired-discovery-comparison.json', paired)
    finish(lines, settings, summary, primary, runs, full, rel, verification)


def ssave(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')


def finish(lines, settings, summary, primary, runs, full, rel, verification):
    lines += ['', '## 主要发现', '',
              '- 50k /1%与0.5%：三种gate pipelines的100/100 runs均满足reference precision /recall targets。NN的API savings分别73.05%与56.62%，Random为72.00%与47.91%，Query-guided为67.85%与52.60%。本次固定policy下NN的mean API cost最低，但没有证明NN在所有queries或各方法最优threshold下都最好。',
              '- 50k /0.2%：Query-guided的nominal API savings为22.13%，高于NN的10.70%和Random的3.57%；然而三者reference passes均0/100。Query-guided mean precision仅85.77%，不能据此宣布quality-constrained payoff。',
              '- 50k /0.1%：Query-guided只剩1.74% nominal savings，90/100 runs census，reference passes为0。0.05%的三种methods全部census、0 savings。',
              '- 10k /0.5%：Random /NN /Query-guided仅9/21/21个runs达标（各100次）。虽然有nominal savings，但未稳定满足targets。1%的10k三种方法均达标，Random与Query-guided的mean API cost又低于NN。',
              '- 因此本轮定位的是tested settings之间的变化，不是一个精确、普适的break-even prevalence。更好的positive discovery有时改善API cost，但必须连同routing、audit和oracle reference quality一起判断。', '',
              '## Full-scan baseline：oracle本身是否达标', '',
              '| N | Prevalence | API cost | TP | FP | FN | Precision | Recall | Both targets |',
              '| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |']
    for f in full:
        cm = f['confusion_matrix']
        lines.append(f"| {f['n']:,} | {f['prevalence']:.2%} | ¥{f['total_known_cached_cost_cny']:.6f} | {cm['tp']} | {cm['fp']} | {cm['fn']} | {f['precision']:.2%} | {f['recall']:.2%} | {f['precision'] >= .9 and f['recall'] >= .9} |")
    lines += ['', '50k的FP在五个prevalence settings中均为18，TP随reference prevalence降低；例如0.05%只有25 TP，precision=25/(25+18)=58.14%。新增25条negatives没有带来额外FP。当前oracle-relative audit约束与DeepSeek的一致性，不能为DeepSeek和dataset reference之间的disagreement提供纠错保证。因此full fallback也不保证reference quality。', '',
              '## Discovery与cost components', '',
              'Training positives按已查询DeepSeek yes计算，并非reference films数量。它衡量discovery yield，不直接决定payoff。下面均为primary gate runs的mean；不同stages的row masks互斥，已支付的label复用，不重复计费。', '',
              '| N | Prevalence | Sampler | Training positives /1,000 | Training ¥ | Routing ¥ | Audit ¥ | Fallback ¥ |',
              '| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |']
    for r in primary:
        lines.append(f"| {r['n']:,} | {r['prevalence']:.2%} | {NAMES[r['method']]} | {r['mean_training_positives']:.1f} | {r['mean_training_cost_cny']:.6f} | {r['mean_routing_cost_cny']:.6f} | {r['mean_audit_cost_cny']:.6f} | {r['mean_fallback_cost_cny']:.6f} |")
    lines += ['', 'Census表示该run最终查询了所有rows。它可能由audit一路读到100%造成，此时remaining fallback labels可以为0；不能仅凭fallback阶段费用为0就声称避免了Full scan。Audit在census时通过也不表示获得了savings。', '',
              '## Direct proxy control与local overhead', '',
              '保留direct score0.5 +同audit作为execution control。它与gate0.030使用同一个trained model；以下是direct control，不与gate的quality混写。', '',
              '| N | Prevalence | Sampler | Direct nominal savings | Reference passes /100 | Census /100 |',
              '| ---: | ---: | --- | ---: | ---: | ---: |']
    for r in summary:
        if r['audit_group'] == 'primary_repeated' and r['execution'] == 'direct_proxy':
            lines.append(f"| {r['n']:,} | {r['prevalence']:.2%} | {NAMES[r['method']]} | {r['mean_api_savings_fraction']:.2%} | {r['reference_quality_pass_count']} | {r['census_count']} |")
    lines += ['', 'Local timings是本机cache replay测量，非live deployment latency。Samplers、LR fit/predict与audit分别记录；Query-guided额外的全pool query scoring按每个query一次计入下表。Embedding vectors复用，但deployment cost不因此为零；此次没有重新测完整cold embedding，也没有真实hardware monetary bill或query-description design labor价格。', '',
              '| N | Prevalence | Sampler | Sampler seconds | Fit+predict seconds | Audit seconds | QG scoring once/query seconds |',
              '| ---: | ---: | --- | ---: | ---: | ---: | ---: |']
    for r in primary:
        scoring = 0
        if r['method'] == 'query_guided':
            scoring = json.loads((ROOT / r['query_guided_directory'] / 'query-preprocessing.json').read_text())['query_scoring_seconds']
        lines.append(f"| {r['n']:,} | {r['prevalence']:.2%} | {NAMES[r['method']]} | {r['mean_sampler_seconds']:.4f} | {r['mean_fit_and_predict_seconds']:.4f} | {r['mean_audit_local_seconds']:.4f} | {scoring:.4f} |")
    lines += ['', '## 实际新增支出与verification', '',
              '实际仅新增25条non-film records的DeepSeek non-thinking responses：25次success，HTTP /parse failures均0，successful usage valuation¥0.004492。其余50,450条unique responses按exact-request cache复用。没有重新实时扫描十个pools，也没有将6,300次logical policy costs相加成真实账单。全部policy replay新增API calls=0。费用为历史response usage对应的中国区valuation，不是provider invoice。', '',
              f"Verification通过：{verification['unique_real_responses_verified']:,}条real responses；4,620个新policy runs逐row masks /cost /output /quality与audit bounds复算；旧1,680个results的frozen hashes不变；110条trajectories的unqueried-label perturbation checks通过；新25条records与此前90,550条used records无ID /normalized text /title overlap。", '',
              'Original-five与primary repeated-audit results在CSV中通过audit_group分开。所有one-class failures、quality failures、census runs均保留；没有按最便宜seed或成功runs筛选报告。', '',
              '## 解释边界与后续A/B', '',
              '- 这是一个DBpedia film workload的controlled sensitivity：10k nested在50k中，不同prevalence的positives和negatives也按规则nested，结果高度相关。不是五个独立datasets。',
              '- Gate0.030源于之前的NN development selection，本轮对所有samplers固定同一gate，回答固定execution policy下的discovery A/B；不是各method经相同tuning budget优化后的最优比较。Raw LR score不是calibrated confidence。',
              '- Query-guided使用既有film /hard-negative descriptions，属于simplified candidate；没有加入simulated human curated100，也没有调用DeepSeek做curator。DeepSeek仍只提供row labels。',
              '- Reference labels只用于pool construction和evaluation；sampling /training /audit只访问相应已查询oracle labels。不能通过改reference labels消除FP来挽救quality。',
              '- 下一项建议先做training budget1,000 vs2,000：固定其他条件，检查更多training是否足以减少routing /audit费用，最后是否真的抵消新增training cost。该A/B尚未运行。',
              '- 对极rare settings，应单独检查现有18个oracle-reference disagreements及baseline quality。若后续改oracle /prompt，必须作为新development branch，对Full scan和proxy同时更换，再用新的data确认；不能把本轮失败覆盖掉。',
              '- Toxic Conversations、Jigsaw、Jev待接入；本轮不声称跨dataset有效。', '',
              '## 可复现文件', '',
              '- [Frozen plan](../rare-positive-ab-plan.md)',
              f'- [Frozen protocol / source / inputs hashes]({rel}frozen-before-evaluation.json)',
              f'- [Verification]({rel}verification.json)',
              f'- [All120 summary groups]({rel}grid-summary.csv)',
              f'- [All6,300 unique policy cells]({rel}grid-runs.csv)',
              f'- [Paired-seed discovery comparison]({rel}paired-discovery-comparison.json)',
              f'- [New25 real-response ledger]({rel}supplemental-scan-summary.json)',
              f'- [Figure PDF]({rel}prevalence-discovery-ab.pdf)', '']
    for name, rows in [('grid-summary.csv', summary), ('grid-runs.csv', runs)]:
        with (DEST / name).open('w', encoding='utf-8-sig', newline='') as target:
            writer = csv.DictWriter(target, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    (ROOT / 'rare-positive-grid-ab-report.md').write_text('\n'.join(lines))
    print(json.dumps({'report': str(ROOT / 'rare-positive-grid-ab-report.md'), 'summary_groups':len(summary), 'policy_runs':len(runs), 'new_API_calls':0}))


if __name__ == '__main__':
    main()
