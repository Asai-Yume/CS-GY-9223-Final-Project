"""Plot LR learning separately from oracle-assisted query quality and API cost."""
import csv
import json
import os
from collections import defaultdict

os.environ.setdefault('MPLCONFIGDIR', '/private/tmp/de-lr-stages-mpl')
os.environ.setdefault('XDG_CACHE_HOME', '/private/tmp/de-lr-stages-cache')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from lr_stage_diagnostics import ROOT, DEST, GRID, ORIGINAL, BUDGETS, STAGES, save_csv

METHODS = ['random', 'nearest_neighbor', 'query_guided']
NAMES = {'random': 'Random', 'nearest_neighbor': 'NN', 'query_guided': 'Query-guided',
         'cluster_bandit': 'Cluster-bandit', 'ai_curated_then_random': 'Curator + Random',
         'ai_curated_then_nn': 'Curator + NN'}
LEVELS = [.01, .005, .002, .001, .0005]


def read(path):
    with path.open(encoding='utf-8-sig') as f:
        return [dict((k, parse(v)) for k, v in r.items()) for r in csv.DictReader(f)]


def parse(value):
    if value in ['', None]: return None
    if value in ['True', 'False']: return value == 'True'
    try: return float(value)
    except ValueError: return value


def stats(row, key, source, source_key=None):
    values = [r[source_key or key] for r in source if r.get(source_key or key) is not None]
    row['n_' + key] = len(values)
    for name, fn in [('mean', np.mean), ('min', np.min), ('max', np.max)]:
        row[name + '_' + key] = float(fn(values)) if values else None


def collect():
    models = []; policies = []
    for path in sorted(DEST.glob('*/budget-*-models.csv')): models += read(path)
    for path in sorted(DEST.glob('*/budget-*-stages.csv')): policies += read(path)
    models += read(DEST / 'fresh-10k/models.csv'); policies += read(DEST / 'fresh-10k/stages.csv')
    assert len(models) == 2860 and len(policies) == 57200
    grouping = lambda r: (r['setting'], r['method'], r['training_budget'])
    mm = defaultdict(list); pp = defaultdict(list)
    for r in models: mm[grouping(r)].append(r)
    for r in policies: pp[grouping(r)].append(r)
    summary = []
    for key, m in mm.items():
        p = pp[key]; trained = [r for r in p if not r['one_class']]
        row = {k: m[0][k] for k in ['study', 'setting', 'n', 'prevalence', 'method', 'training_budget']}
        row.update(model_attempts=len(m), fitted_models=sum(not r['one_class'] for r in m),
                   audit_runs=len(p), full_scan_api_cost_cny=p[0]['full_scan_api_cost_cny'],
                   census_fraction=float(np.mean([r['census'] for r in p])),
                   fallback_fraction=float(np.mean([r['fallback'] for r in p])),
                   outputs_matching_oracle_fraction=float(np.mean([r['differences_from_full_oracle'] == 0 for r in p])))
        for prefix in ['heldout_lr', 'untrained_lr', 'untrained_after_routing']:
            for metric in ['precision', 'recall', 'f1', 'fpr', 'fp', 'fn']:
                stats(row, prefix + '_' + metric, m)
        for metric in ['precision', 'recall', 'f1']:
            stats(row, 'final_all_' + metric, p)
            stats(row, 'paired_final_untrained_' + metric, trained, 'final_untrained_' + metric)
        for field in ['api_cost_cny', 'api_savings_fraction', 'oracle_coverage_fraction',
                      'routing_fixed_errors', 'routing_introduced_errors', 'audit_fixed_errors', 'audit_introduced_errors']:
            stats(row, field, p)
        for field in ['training_positives', 'untrained_rows', 'untrained_reference_positives', 'heldout_routed_fraction_at_003',
                      'heldout_auto_no_false_negatives_at_003', 'initial_auto_no_oracle_positives']:
            stats(row, field, m)
        for stage in STAGES:
            stats(row, stage + '_cost_cny', p); stats(row, stage + '_labels', p)
        summary.append(row)
    assert len(summary) == 572
    save_csv(DEST / 'model-diagnostics.csv', models)
    save_csv(DEST / 'policy-stage-diagnostics.csv', policies)
    save_csv(DEST / 'summary.csv', summary)
    return models, policies, summary


def heatmap(summary, n, metric):
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 12.2))
    cmap = plt.get_cmap('RdYlBu_r').copy(); cmap.set_bad('#e5e7eb')
    for ax, method in zip(axes, METHODS):
        cells = [[next(r for r in summary if r['n'] == n and r['study'] == 'dense_grid'
                       and r['method'] == method and r['prevalence'] == p and r['training_budget'] == b)
                  for p in LEVELS] for b in BUDGETS]
        field = 'heldout_lr_' + metric
        values = np.array([[np.nan if r['mean_' + field] is None else 100*r['mean_' + field] for r in rr] for rr in cells])
        im = ax.imshow(values, vmin=0, vmax=100, cmap=cmap, aspect='auto')
        for y, rr in enumerate(cells):
            for x, r in enumerate(rr):
                valid = r['n_' + field]; val = values[y, x]
                text = 'N/A' if not valid else f'{val:.1f}' + (f'\n({valid}/5)' if valid < 5 else '')
                rgb = cmap(val/100)[:3] if valid else (1, 1, 1)
                color = 'white' if np.dot(rgb, [.299, .587, .114]) < .48 else '#0f172a'
                ax.text(x, y, text, ha='center', va='center', fontsize=9, color=color)
        ax.set_title(NAMES[method], loc='left', fontsize=15)
        ax.set_xticks(range(5), [f'{p:.2%}'.rstrip('0').rstrip('.') for p in LEVELS])
        ax.set_yticks(range(len(BUDGETS)), [f'{b:,}' for b in BUDGETS])
        ax.set(xlabel='Query / training pool prevalence', ylabel='Training budget')
        ax.set_xticks(np.arange(-.5, 5, 1), minor=True)
        ax.set_yticks(np.arange(-.5, len(BUDGETS), 1), minor=True)
        ax.grid(which='minor', color='white', linewidth=.7); ax.tick_params(which='minor', left=False, bottom=False)
        for spine in ax.spines.values(): spine.set_visible(False)
    fig.subplots_adjust(left=.075, right=.91, top=.88, bottom=.13, wspace=.32)
    cax = fig.add_axes([.94, .25, .012, .52]); cb = fig.colorbar(im, cax=cax)
    cb.set_label('Standalone LR ' + metric.capitalize() + ' (%)')
    fig.suptitle(f'Standalone LR {metric.capitalize()} | {n:,}-row training/query pools', x=.045, y=.975, ha='left', fontsize=17)
    fig.text(.045, .94, 'Every cell uses the SAME 20,000 evaluation rows (1% positives). No routing, audit, or oracle replacement.', fontsize=10, color='#475569')
    fig.text(.045, .072, 'Numbers are means over defined model metrics. (k/5) = fewer than five defined values; N/A is not zero.', fontsize=10)
    fig.text(.045, .044, 'One-class models cannot fit LR; precision is also undefined if no yes is predicted. Counts are saved separately.', fontsize=9, color='#475569')
    fig.text(.045, .022, 'Previously used evaluation set: retrospective diagnosis, not fresh confirmation. LR decision threshold = 0.5.', fontsize=9, color='#475569')
    for ext in ['png', 'pdf']: fig.savefig(DEST / f'standalone-lr-{metric}-{n//1000}k.{ext}', dpi=165)
    plt.close(fig)


def quality_cost(summary, setting):
    rows = [r for r in summary if r['setting'] == setting]
    n, prevalence = int(rows[0]['n']), rows[0]['prevalence']
    fig, axes = plt.subplots(3, 3, figsize=(15, 10.4), sharex=True)
    colors = ['#2563eb', '#059669', '#9333ea']
    x = np.array(BUDGETS); width = np.minimum(np.r_[np.diff(x)[0], np.diff(x)], np.r_[np.diff(x), np.diff(x)[-1]])*.72
    for col, method in enumerate(METHODS):
        rs = sorted([r for r in rows if r['method'] == method], key=lambda r: r['training_budget'])
        for metric, color in zip(['precision', 'recall', 'f1'], colors):
            y = [100*r['mean_heldout_lr_' + metric] if r['mean_heldout_lr_' + metric] is not None else np.nan for r in rs]
            axes[0, col].plot(x, y, 'o-', color=color, markersize=3, label='LR ' + metric.capitalize())
            partial = [i for i, r in enumerate(rs) if 0 < r['n_heldout_lr_' + metric] < 5]
            if partial:
                axes[0, col].scatter(x[partial], np.array(y)[partial], marker='D', facecolor='white', edgecolor=color, s=25, zorder=5)
        axes[0, col].set(title=NAMES[method], ylabel='Fixed 20k evaluation (%)', ylim=(-2, 103))
        axes[0, col].legend(fontsize=8, frameon=False, loc='lower right')
        for prefix, label, color in zip(['untrained_lr', 'untrained_after_routing', 'paired_final_untrained'],
                                        ['LR only', 'After routing', 'After audit / fallback'], colors):
            y = [100*r['mean_' + prefix + '_f1'] if r['mean_' + prefix + '_f1'] is not None else np.nan for r in rs]
            axes[1, col].plot(x, y, 'o-', color=color, markersize=3, label=label)
        axes[1, col].set(ylabel='Stage F1: budget-specific subset (%)', ylim=(-2, 103))
        axes[1, col].legend(fontsize=8, frameon=False, loc='lower right')
        bottom = np.zeros(len(rs))
        for stage, color in zip(STAGES, ['#64748b', '#38bdf8', '#f59e0b', '#ef4444']):
            vals = np.array([r['mean_' + stage + '_cost_cny'] for r in rs])
            axes[2, col].bar(x, vals, bottom=bottom, width=width, color=color, label=stage.capitalize())
            bottom += vals
        axes[2, col].plot(x, bottom, '-', color='#0f172a', lw=1, label='Total API cost')
        axes[2, col].axhline(rs[0]['full_scan_api_cost_cny'], color='#475569', ls='--', label='Full scan')
        axes[2, col].set(ylabel='Whole-query API cost (CNY)', xlabel='Training budget', ylim=(0, rs[0]['full_scan_api_cost_cny']*1.1))
        axes[2, col].legend(fontsize=7, ncol=2, frameon=False, loc='upper right')
        for ax in axes[:, col]:
            ax.grid(axis='y', alpha=.15); ax.set_axisbelow(True); ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle(f'LR learning, oracle corrections, and cost | {n:,} rows, {prevalence:.2%} query positives', fontsize=15)
    fig.text(.5, .038, 'Top: same 20k /1% evaluation for all budgets. Middle: identical non-training rows across stages within each model; sets vary across budgets.', ha='center', fontsize=9)
    fig.text(.5, .017, 'Hollow diamonds: fewer than 5 defined LR metrics (counts in heatmaps/CSV). Cost includes failures and 20 audits/seed. Historical API cost only.', ha='center', fontsize=9, color='#475569')
    fig.tight_layout(rect=[0, .06, 1, .96])
    for ext in ['png', 'pdf']: fig.savefig(DEST / f'quality-cost-{setting}.{ext}', dpi=165)
    plt.close(fig)


def historical_tables(history):
    groups = defaultdict(list)
    for r in history: groups[(r['study'], r['method'], r['training_budget'], r['C'])].append(r)
    summaries = []
    for (study, method, budget, C), rs in groups.items():
        row = dict(study=study, method=method, training_budget=budget, C=C, models=len(rs), fitted_models=sum(not r['one_class'] for r in rs))
        for prefix in ['heldout_lr', 'historical_final', 'historical_pre_all']:
            for m in ['precision', 'recall', 'f1']: stats(row, prefix + '_' + m, rs)
        for field in ['historical_api_cost_cny', 'historical_api_savings_fraction', 'historical_census']: stats(row, field, rs)
        summaries.append(row)
    save_csv(DEST / 'historical-summary.csv', summaries)
    mapping = {(r['method'], r['seed'], r['training_budget']): r for r in history if r['study'] == 'curation'}
    old = json.loads((ORIGINAL / 'confidence-routing-2026-12-08/results.json').read_text())['records']
    rows = []
    for r in old:
        model = mapping[r['method'], r['seed'], r['budget']]
        row = {k: r[k] for k in ['method', 'seed', 'budget', 'threshold', 'one_class', 'logical_api_cost_cny', 'api_savings_fraction']}
        for metric in ['precision', 'recall', 'f1']:
            row['standalone_lr_' + metric] = model['heldout_lr_' + metric]
            row['pre_all_' + metric] = r['pre_reference_metrics'][metric] if r['pre_reference_metrics'] else None
            row['final_all_' + metric] = r['final_reference_metrics'][metric]
        for stage in STAGES: row[stage + '_cost_cny'] = r[stage + '_cost_cny']
        rows.append(row)
    assert len(rows) == 315
    save_csv(DEST / 'historical-routing-policies.csv', rows)
    return summaries


def nn_focus(summary, setting):
    rs = sorted([r for r in summary if r['setting'] == setting and r['method'] == 'nearest_neighbor'], key=lambda r: r['training_budget'])
    x = np.array(BUDGETS)
    fig, axes = plt.subplots(3, 1, figsize=(8, 10), sharex=True)
    colors = ['#2563eb', '#059669', '#9333ea']
    for metric, color in zip(['precision', 'recall', 'f1'], colors):
        key = 'mean_heldout_lr_' + metric
        vals = np.array([100*r[key] if r[key] is not None else np.nan for r in rs])
        axes[0].plot(x, vals, 'o-', color=color, markersize=3, label=metric.capitalize())
        partial = [i for i, r in enumerate(rs) if 0 < r['n_heldout_lr_' + metric] < 5]
        axes[0].scatter(x[partial], vals[partial], marker='D', s=28, facecolor='white', edgecolor=color, zorder=5)
        axes[1].plot(x, [100*r['mean_final_all_' + metric] for r in rs], 'o-', color=color, markersize=3, label=metric.capitalize())
    axes[0].set(title='1. LR alone: same 20k evaluation rows (1% positives)', ylabel='Quality (%)', ylim=(-2, 103))
    axes[1].set(title='2. Final pipeline: original query pool, including DeepSeek', ylabel='Quality (%)', ylim=(-2, 103))
    bottom = np.zeros(len(rs)); width = np.minimum(np.r_[np.diff(x)[0], np.diff(x)], np.r_[np.diff(x), np.diff(x)[-1]])*.72
    for stage, color in zip(STAGES, ['#64748b', '#38bdf8', '#f59e0b', '#ef4444']):
        values = np.array([r['mean_' + stage + '_cost_cny'] for r in rs])
        axes[2].bar(x, values, bottom=bottom, width=width, color=color, label=stage.capitalize()); bottom += values
    axes[2].plot(x, bottom, color='#0f172a', lw=1, label='Total')
    axes[2].axhline(rs[0]['full_scan_api_cost_cny'], ls='--', color='#475569', label='Full scan')
    axes[2].set(title='3. Cost to produce and check the final result', ylabel='API cost (CNY)', xlabel='Training budget', ylim=(0, rs[0]['full_scan_api_cost_cny']*1.12))
    for ax in axes:
        ax.legend(ncol=3, fontsize=8, frameon=False, loc='lower right' if ax is not axes[2] else 'upper right')
        ax.grid(axis='y', alpha=.15); ax.set_axisbelow(True); ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle(f"NN | {int(rs[0]['n']):,} query rows | {rs[0]['prevalence']:.2%} query positives", fontsize=15)
    fig.text(.5, .037, 'Hollow diamonds: fewer than 5 defined LR metrics; no LR model means N/A.\nLR evaluation and final-query metrics use different populations; do not subtract them.', ha='center', fontsize=9)
    fig.text(.5, .011, 'Retrospective evaluation; fixed settings. Cost includes failures and 20 audits/seed. API only.', ha='center', fontsize=8, color='#475569')
    fig.tight_layout(rect=[0, .075, 1, .965])
    for ext in ['png', 'pdf']: fig.savefig(DEST / f'nn-learning-final-cost-{setting}.{ext}', dpi=165)
    plt.close(fig)


def pct(v): return 'N/A' if v is None else f'{v:.2%}'


def report(summary, history, models, policies):
    rel = 'artifacts/lr-stage-diagnostics-v1/'
    selected = sorted([r for r in summary if r['setting'] == 'p1pct-50k' and r['method'] == 'nearest_neighbor'
                       and r['training_budget'] in [500, 1000, 1250, 2000, 5000]], key=lambda r: r['training_budget'])
    lines = ['# LR 本身、routing、audit /fallback与cost：回顾性诊断', '',
        '日期：2026-12-09。没有新 data 或 API calls；旧 experiments、criteria、routing threshold与cost ledger保持不变。', '',
        '**结论：final quality确实会掩盖LR差异，但不能全部归因于audit /fallback。下方50k /1% /NN例子的主要corrections发生在routing；极rare setting则经常在audit /fallback阶段查询到几乎全部rows。更多training也没有使standalone LR quality单调上升。**', '',
        '## 三种evaluation，分别回答什么', '',
        '| View | Population | 能回答的问题 |', '| --- | --- | --- |',
        '| Standalone LR | 所有models使用同一20,000条、200 positives（1%）的evaluation set | training budget /selection改变后，LR本身学得怎么样？ |',
        '| Stage comparison | 对每个model，固定其未用于training的query rows，依次比较LR、routing后、audit /fallback后 | 哪个阶段修正或引入了errors？ |',
        '| Final quality与cost | 原完整query pool | 实际pipeline最终输出怎么样，共用了多少钱？ |', '',
        '固定20k set与所有training/query pools按row ID、normalized text和title无重叠，但它之前已用于curation与method分析。本次是retrospective development diagnosis，不能称为新的independent confirmation。所有heldout quality均按evaluation prevalence=1%报告；heatmap columns是query/training pool的prevalence，不能把它们误称为对应rare prevalence下的deployment Precision。', '',
        'LR独立判yes/no使用原decision threshold0.5；实际pipeline的0.03是routing gate，用来决定哪些rows交给DeepSeek。没有重新调这两个threshold。LR score也没有在此被宣称为calibrated probability。', '',
        'One-class表示无法fit LR，standalone metrics记N/A。已经fit但不预测任何yes时，Precision也记N/A，Recall/F1仍按实际confusion matrix计算；均值旁保存每个metric的有效分母。Pipeline cost保留所有失败cases。Top learning curves的mean只包含defined metrics，不把不能训练的case伪装成0分或DeepSeek分数。', '',
        '## 当前50k /1% /NN：quality相近，cost先降后升', '',
        '| Budget | LR Precision /Recall（固定20k） | LR F1 | Final query Precision /Recall | API cost | API savings |',
        '| ---: | ---: | ---: | ---: | ---: | ---: |']
    for r in selected:
        lines.append(f"| {int(r['training_budget']):,} | {pct(r['mean_heldout_lr_precision'])} /{pct(r['mean_heldout_lr_recall'])} | {pct(r['mean_heldout_lr_f1'])} | {pct(r['mean_final_all_precision'])} /{pct(r['mean_final_all_recall'])} | ¥{r['mean_api_cost_cny']:.4f} | {pct(r['mean_api_savings_fraction'])} |")
    lines += ['', '上表各budget均5/5 models可训练。LR更少漏掉films的同时可能增加false positives，所以Precision与F1不一定随budget提高；final query Precision接近97%，也不能据此认为所有LR一样好。固定evaluation与query是不同population，不能将表中两列Precision直接相减作为correction数量。', '',
              f'[NN单独对照：LR learning /final quality /cost]({rel}nn-learning-final-cost-p1pct-50k.png)', '',
              '中排stage图只在同一个model内部固定untrained rows。NN /Query-guided会优先把positives选入training，所以随着budget增大，剩余subset的positive prevalence也会改变；不能把中排跨budget的F1下降直接解释成LR退步。判断learning用上排固定20k；判断stage corrections用同一budget内的三条线及逐条error accounting。', '',
              f'![Learning, corrections and cost: 50k /1%]({rel}quality-cost-p1pct-50k.png)', '',
              '### Cost分解（同一50k /1% /NN）', '',
              '| Budget | Training | Routing | Audit | Remaining fallback | Total API cost |',
              '| ---: | ---: | ---: | ---: | ---: | ---: |']
    for r in selected:
        costs = ' | '.join(f"¥{r['mean_' + stage + '_cost_cny']:.4f}" for stage in STAGES)
        lines.append(f"| {int(r['training_budget']):,} | {costs} | ¥{r['mean_api_cost_cny']:.4f} |")
    r = next(r for r in selected if r['training_budget'] == 1250)
    lines += ['', f"以budget1,250为例，routing平均修正{r['mean_routing_fixed_errors']:.2f}个LR errors、引入{r['mean_routing_introduced_errors']:.2f}个reference errors；随后audit /fallback平均修正{r['mean_audit_fixed_errors']:.2f}个、引入{r['mean_audit_introduced_errors']:.2f}个。这些是同一未训练query rows上的逐条比较。此setting没有census，remaining fallback cost为0；主要quality变化已在routing发生。", '',
        'Audit仍占较大cost，却未必修正许多errors：它还要通过抽查确认auto-no区域没有漏掉太多matches。Quality变化小不代表audit查询少；相反，certification本身就可能很贵。DeepSeek也会与reference有分歧，因此oracle correction并非只会改善reference quality。', '',
        'Budget增大，training cost上升、routing cost下降，audit cost不一定同步下降。总cost的低点由这些项共同决定；standalone F1高、找到更多positives，都不能单独保证payoff。', '',
        '## 0.1% positives：LR改善被接近Full scan的过程掩盖', '',
        '| 50k /NN budget | LR Precision /Recall（固定1% evaluation） | LR F1 | Final query Precision | Census runs /100 | API savings |',
        '| ---: | ---: | ---: | ---: | ---: | ---: |']
    for budget in [1000, 2000, 5000]:
        r = next(r for r in summary if r['setting'] == 'p0p1pct-50k' and r['method'] == 'nearest_neighbor' and r['training_budget'] == budget)
        lines.append(f"| {budget:,}（{r['fitted_models']}/5 fits） | {pct(r['mean_heldout_lr_precision'])} /{pct(r['mean_heldout_lr_recall'])} | {pct(r['mean_heldout_lr_f1'])} | {pct(r['mean_final_all_precision'])} | {round(100*r['census_fraction'])} | {pct(r['mean_api_savings_fraction'])} |")
    lines += ['', 'Budget2,000与5,000均5/5 fits，LR Recall /F1有所改善，但final Precision仍接近Full DeepSeek的73.53%，API savings也接近0。Budget1,000只有4/5 fits，mean质量带有survivor conditioning，不能忽略这个分母直接比较。', '',
              'Census表示所有rows最终都被DeepSeek处理，不等同于代码中的fallback flag：audit本身也可能走到100%查询，所以看“fallback=0”不能断言没有Full scan。', '',
              f'![Learning, corrections and cost: 50k /0.1%]({rel}quality-cost-p0p1pct-50k.png)', '',
              '### 同一个rare setting，不同discovery已经产生明显差异', '',
              '固定50k query /0.1% positives /budget2,000，三种methods均5/5 fits。Standalone F1仍统一在同一20k /1% evaluation计算。', '',
              '| Method | Standalone LR F1 | Final query Precision | API cost | Nominal API savings | Census runs /100 |',
              '| --- | ---: | ---: | ---: | ---: | ---: |']
    for method in METHODS:
        r = next(r for r in summary if r['setting'] == 'p0p1pct-50k' and r['method'] == method and r['training_budget'] == 2000)
        lines.append(f"| {NAMES[method]} | {pct(r['mean_heldout_lr_f1'])} | {pct(r['mean_final_all_precision'])} | ¥{r['mean_api_cost_cny']:.4f} | {pct(r['mean_api_savings_fraction'])} | {round(100*r['census_fraction'])} |")
    lines += ['', 'Discovery的learning效果并没有消失：Random、NN、Query-guided的LR F1差异很大，却在final Precision中被压缩。Query-guided还能节省约18.08%的API cost，不能把整个0.1% setting简单概括成“全部Full scan /零savings”。', '',
              '这18.08%是nominal savings。Final Precision约74.10%，未满足原90%要求；Full DeepSeek在此query上本身也只有73.53% Precision。应同时报告相对baseline的cost–quality operating point，以及是否满足原absolute targets，而不是因为target未通过就删除这个有价值的结果。没有改target或根据本次20k结果换default。', '',
              '## Standalone LR heatmaps', '', '每一格都使用相同20k evaluation /1% positives。Columns描述training pool的positives比例；数字是continuous quality，不是pass rate。', '']
    for n in [50000, 10000]:
        for metric in ['precision', 'recall', 'f1']:
            lines.append(f'[{n:,} training/query rows：LR {metric.capitalize()} heatmap]({rel}standalone-lr-{metric}-{n//1000}k.png)')
        lines.append('')
    lines += ['## 之前的实验：哪些是LR，哪些是pipeline', '',
        '| 实验 | 此次复查 | 正确解释 |', '| --- | --- | --- |',
        '| 最初Random LR pilot（C=1，15 runs） | 按原training IDs重建，补固定20k LR metrics；原pre-audit metrics逐项复现 | 全部census后的高quality来自Full DeepSeek，不是LR达到同等水平 |',
        '| 早期C /Random /NN diagnostics（160 records） | 补相同evaluation的LR metrics；保留原C、budgets与one-class | 原pre-query output包含paid training answers；已有unqueried metrics与本次固定evaluation的population不同 |',
        '| Curation /selection comparison（120 records） | 重现已保存20k test predictions与metrics | 这批20k numbers本来就是standalone LR，并没有被audit盖住；同报告的cost来自另一个10k query pool |',
        '| Score routing（315 policies）与threshold sweep（24 levels） | 加入对应固定LR的20k metrics，保留各threshold原cost | 同一个LR changing gate会改变routing /audit cost；不是LR越调越聪明 |',
        '| Fresh query（10 models、200 primary gate runs） | 重现原pool scores，补固定20k LR与paired stages | Final quality属于pipeline；本次20k复查不产生新的fresh confirmation |',
        '| Scale /rare-positive grid /1,000 vs2,000 /dense budgets | 当前19档grid包含这些settings与旧budgets；复查57,000 primary gate runs | 所有final图需要与LR-only、oracle coverage及cost一起解释 |', '',
        '### 原curation study：training budget1,000', '',
        '| Selection | LR Precision /Recall（20k） | Final query Precision /Recall（原10k） | 原API savings |',
        '| --- | ---: | ---: | ---: |']
    for r in history:
        if r['study'] == 'curation' and r['training_budget'] == 1000:
            lines.append(f"| {NAMES[r['method']]} | {pct(r['mean_heldout_lr_precision'])} /{pct(r['mean_heldout_lr_recall'])} | {pct(r['mean_historical_final_precision'])} /{pct(r['mean_historical_final_recall'])} | {pct(r['mean_historical_api_savings_fraction'])} |")
    lines += ['', 'Curator表示simulated human curation（Codex代替用户挑examples），不是DeepSeek selector；curator工作和local compute尚未计价。这里使用原audit重复次数，不能与后续100次audit均值当成完全相同protocol。', '',
              '### 原threshold sweep：LR本身没有变化', '',
              '| Gate | 固定LR Precision /Recall（20k） | Final query Precision /Recall（10k） | Mean API cost | API savings |',
              '| ---: | ---: | ---: | ---: | ---: |']
    for r in read(DEST / 'historical-threshold-comparison.csv'):
        if r['threshold'] in [0, .01, .03, .05, .1, .5, 1]:
            lines.append(f"| {r['threshold']:.3f} | {pct(r['fixed_heldout_lr_precision'])} /{pct(r['fixed_heldout_lr_recall'])} | {pct(r['mean_reference_precision'])} /{pct(r['mean_reference_recall'])} | ¥{r['mean_api_cost_cny']:.4f} | {pct(r['mean_api_savings_fraction'])} |")
    dense = [r for r in models if r['study'] == 'dense_grid']
    lines += ['', '## Verification与使用边界', '',
        f'- Dense grid共{len(dense):,}个model attempts，其中{sum(not r["one_class"] for r in dense):,}个可训练models用原IDs /labels /settings重建，所有已存pool scores、0.5 decisions与0.03 routing decisions均复现；{sum(r["one_class"] for r in dense)}个one-class cases保留N/A。另复查fresh10个models。',
        f'- {len(policies):,}次primary gate runs的final metrics由stored outputs重建，与旧records逐项一致；同一untrained rows上，raw errors减去每阶段修正数、加上新引入数，等于final errors。Stage costs之和等于原total。',
        '- P/R/F1的quality均值按5个models组织；20次audit只是同一个model下的重复，不是20个新的LR models或独立queries。Raw model evidence保存coefficients、training IDs和packed heldout predictions，支持复核。',
        '- 本次是diagnostic refits与plotting，不是新的paid scan，也没有重跑sampling/audit或修改旧results。所有source hashes保留；没有重新挑有利seeds或移除失败cases。',
        '- 早期C diagnostics的one-class records原本没有audit ledger；这部分按原protocol的full fallback规则记完整oracle cost，并用historical_cost_origin标注。可训练cases使用原存ledger，没有补造observed audit结果。',
        '- API cost来自原query的真实token usage valuation，research refit与20k evaluation成本不混入deployment ledger；原local compute/hardware仍未完整计价。', '',
        '现在可以清楚分开：LR是否学得更好；哪些errors由oracle修正；这些training、routing、certification开销加起来，是否比Full scan便宜。最终的research结论需要同时依赖这三层证据。', '',
        '## Artifacts', '',
        f'- [全部model diagnostics]({rel}model-diagnostics.csv)、[全部primary stage records]({rel}policy-stage-diagnostics.csv)、[summary与有效分母]({rel}summary.csv)。',
        f'- [历史295条model records]({rel}historical-models.csv)、[历史summary]({rel}historical-summary.csv)、[原315条routing policies对照]({rel}historical-routing-policies.csv)、[threshold对照]({rel}historical-threshold-comparison.csv)。',
        f'- [Diagnostic plan]({rel}plan.json)、[原source hashes]({rel}source-hashes.json)、[verification]({rel}verification.json)。',
        '- `lr_stage_diagnostics.py`产生诊断records，`report_lr_stage_diagnostics.py`产生本报告与图；均只使用local artifacts。', '']
    (ROOT / 'lr-stage-diagnostics-report.md').write_text('\n'.join(lines))


def main():
    assert (DEST / 'complete.json').exists()
    models, policies, summary = collect()
    history = historical_tables(read(DEST / 'historical-models.csv'))
    for n in [10000, 50000]:
        for metric in ['precision', 'recall', 'f1']: heatmap(summary, n, metric)
    for setting in sorted({r['setting'] for r in summary if r['study'] == 'dense_grid'}): quality_cost(summary, setting)
    for setting in ['p1pct-50k', 'p0p1pct-50k']: nn_focus(summary, setting)
    report(summary, history, models, policies)
    print(json.dumps({'model_records': len(models), 'stage_records': len(policies), 'summary_cells': len(summary), 'historical_groups': len(history)}))


if __name__ == '__main__': main()
