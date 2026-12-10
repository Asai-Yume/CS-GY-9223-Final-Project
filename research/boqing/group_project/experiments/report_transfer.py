"""Report completed transfer studies without rerunning models or APIs."""
import argparse
import importlib
import json

import plant_experiment  # Set the existing local Python dependency paths.
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def percentage(value):
    return 'N/A' if value is None else f'{100 * value:.2f}%'


def main(task):
    p = importlib.import_module(task + '_experiment')
    title = 'DBpedia plant' if task == 'plant' else 'Toxic Conversations'
    report_name = 'plant-payoff-report.md' if task == 'plant' else 'toxic-payoff-report.md'
    verification = json.loads((p.OUT / 'verification.json').read_text())
    assert verification['passed']
    evaluation = json.loads((p.DATA / p.EVAL / 'manifest.json').read_text())
    settings = []
    for setting in p.SETTINGS:
        summary = json.loads((p.OUT / setting / 'summary.json').read_text())
        full = json.loads((p.OUT / setting / 'full-scan-summary.json').read_text())
        manifest = json.loads((p.DATA / setting / 'manifest.json').read_text())
        assert full['complete']
        settings.append((setting, manifest, full, [r for r in summary if r['execution'] == 'score_routing']))
    lines = [f'# {title}: fixed-policy payoff experiment', '',
             '更新：2026-12-09。真实 Full DeepSeek scan 与 Random / NN LR comparison 已完成；'
             '保留 LR 单独效果、最终 query 效果、各阶段 cost。不是 gold-label 模拟，也没有人手挑选 training examples。', '',
             '## 固定设置', '',
             '- DeepSeek Flash non-thinking；每条 record一个primary yes/no request；primary task prompt在该dataset的oracle outcomes出现前固定。格式异常及额外请求单独记录。',
             '- Random 与 NN：各5 paired seeds，training budget1,000，共享 initial100；NN每轮保留20% random exploration。',
             '- Frozen MiniLM、LR C=10 / balanced、LR decision threshold0.5、routing threshold0.030。',
             '- Score<0.030 暂时 No，其余未标注 rows 交给 DeepSeek；之后用原 audit。'
             '每个 model20次 audit，共100次 primary runs /method /setting；另保留 original-seed diagnostics。',
             '- Targets仍为 reference Precision>=90%、Recall>=90%。连续 quality 与 cost照常报告；'
             '达不到 target 也不删除。Audit 的 guarantee 相对 DeepSeek，不等于 reference correctness。',
             '- Training /routing /audit /fallback按互斥row masks计费；同一 row 在一个 policy 内只计一次。', '',
             '## Final query quality 与 API cost', '',
             '表中每个 proxy 值为5个training seeds ×20次audit的平均。Full scan只对应一份真实oracle输出。'
             '所有方法比较同一query pool；API cost是成功响应的usage valuation，尚未加入local compute计价。', '',
             '| Setting | Method | Precision | Recall | F1 | API cost CNY | API savings | 达到P/R targets | Census |',
             '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for setting, manifest, full, summaries in settings:
        label = f"{manifest['n']:,} / {100 * manifest['prevalence']:.3f}%"
        fm = full['reference_metrics']
        feasible = (fm['precision'] or 0) >= .9 and (fm['recall'] or 0) >= .9
        lines.append(f"| {label} | Full scan | {percentage(fm['precision'])} | {percentage(fm['recall'])} | {percentage(fm['f1'])} | {full['total_cost_cny']:.4f} | — | {'Yes' if feasible else 'No'} | 1/1 |")
        for r in summaries:
            lines.append(f"| {label} | {'Random' if r['method']=='random' else 'NN'} + routing + audit | "
                         f"{percentage(r['final_reference_precision_mean'])} | {percentage(r['final_reference_recall_mean'])} | "
                         f"{percentage(r['final_reference_f1_mean'])} | {r['api_cost_cny_mean']:.4f} | "
                         f"{percentage(r['api_savings_fraction_mean'])} | {r['reference_quality_pass_count']}/{r['runs']} | {r['census_count']}/{r['runs']} |")
    lines += ['', 'Census表示最终每条row都查询了DeepSeek，即使fallback字段为False也可能发生。'
              '不达targets的cost savings只是nominal savings，不能称为在原quality要求下实现payoff。', '',
              '## Standalone LR：不含 DeepSeek 帮忙修正', '',
              f"固定evaluation：{evaluation['n']:,}条、{evaluation['positives']:,} positives，"
              f"prevalence={percentage(evaluation['prevalence'])}。它与所有query pools按row ID和normalized text分离。"
              '下表的query prevalence描述training来源；evaluation prevalence始终固定，不能把这些Precision当成rare deployment Precision。', '',
              '| Query setting | Method | Training positives平均 | Fit成功 | LR Precision | LR Recall | LR F1 |',
              '| --- | --- | ---: | ---: | ---: | ---: | ---: |']
    for setting, manifest, full, summaries in settings:
        for r in summaries:
            lines.append(f"| {setting} | {'Random' if r['method']=='random' else 'NN'} | {r['training_positives_mean']:.1f} | "
                         f"{r['trained_models']}/5 | {percentage(r['lr_test_precision_mean'])} ({r['lr_test_precision_valid_models']}/5) | "
                         f"{percentage(r['lr_test_recall_mean'])} ({r['lr_test_recall_valid_models']}/5) | {percentage(r['lr_test_f1_mean'])} |")
    lines += ['', 'One-class runs没有可训练的LR，standalone值记N/A；其full-fallback费用与最终输出仍包含在主表。'
              'Precision没有任何predicted positives时也记N/A；表中显示各metric的有效models分母。', '',
              '## Cost breakdown', '',
              '| Setting | Method | Training CNY | Routing CNY | Audit CNY | Fallback CNY | Sampler seconds | Fit + query inference seconds |',
              '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for setting, manifest, full, summaries in settings:
        for r in summaries:
            values = ' | '.join(f"{r[stage + '_cost_cny_mean']:.4f}" for stage in ['training', 'routing', 'audit', 'fallback'])
            lines.append(f"| {setting} | {'Random' if r['method']=='random' else 'NN'} | {values} | "
                         f"{r['sampler_seconds_mean']:.3f} | {r['fit_and_predict_seconds_mean']:.3f} |")
    lines += ['', 'Local seconds不包含真实API等待；offline replay walltime不能当作线上proxy latency。'
              'Embeddings的cold timing保存于各setting的embedding-config.json；rare pools复用row vectors时明确标为cold time未独立测量。', '',
              '## 实际运行记录与边界', '',
              f"- 本dataset取得{verification['real_unique_cached_responses']:,}条unique records的真实labels；"
              f"成功响应API cost合计约¥{verification['successful_api_cost_cny']:.4f}。不同settings共享cache，不把表中各policy costs相加当账单。",
              f"- API attempts={verification['api_attempts']:,}，HTTP failures={verification['http_failures']}，parse failures={verification['parse_failures']}。",
              '- HTTP失败若无usage，其实际billing仍unknown；保守预留见live-invocation ledger，不擅自写成0。',
              '- Proxy cost回放采用已记录的per-row token usage和prefix-cache命中；独立live运行时的cache pattern与latency可能不同。',
              '- 中国区price来源：[DeepSeek官方价目](https://api-docs.deepseek.com/zh-cn/quick_start/pricing/)，核对日期2026-12-09。金额是usage valuation，不是provider invoice。',
              '- Primary task definition、routing threshold、LR、sampler均未根据quality结果调参；本轮只比较固定budget1,000。',
              '- 共享records的settings不是独立replications；重复audit也不是100个独立训练models。',
              '- Jev未接入；需要组员的同row /同predicate outputs与usage。没有用另一个model冒充Jev。',
              '- 未完成完整local monetary billing、live proxy latency或系统性audit false-acceptance /coverage验证。']
    if task == 'toxic':
        repair = json.loads((p.OUT / 'format-repair-ledger.json').read_text())
        natural_full = next(full for setting, _, full, _ in settings if setting == 'natural/all-train')
        rare_full = next(full for setting, _, full, _ in settings if setting == 'p0p1pct/40k')
        rare_metrics = rare_full['reference_metrics']
        lines += [f"- 保留1条primary格式异常：原comment为`Read below.`，模型要求补充内容。"
                  f"按记录的format-repair policy，仅为该异常加明确的literal-comment边界，重试一次；"
                  f"system prompt /model /decoding不变，没有读取reference label。额外cost¥{repair['known_new_cost_cny']:.6f}，"
                  '原响应和retry响应均保存，两次费用均进入该row的policy cost。',
                  f"- 实际successful HTTP responses={verification['successful_http_responses']:,}；"
                  f"resolved format-error rows={verification['format_repaired_rows']}。原parse failure仍保留计数。",
                  '- 数据来自[MTEB Toxic Conversations](https://huggingface.co/datasets/mteb/toxic_conversations_50k)，'
                  '固定revision3969dd5d574dfe3a2427e3a544b64ee8dcaf9936，CC-BY-4.0。'
                  '源头是Civil Comments /2019 Jigsaw unintended-bias task，不等同于计划中的Wikipedia Jigsaw threat task。',
                  '- 原train50,000条去重后49,880条；natural large用全部unique records。Controlled rare large用40k，避免重复rows或借用evaluation数据凑50k。',
                  '- Public benchmark pool是本轮独立固定的，尚未确认与组员Jev使用的rows一致。']
        lines += ['', '## 为什么这里不能报告达标 payoff', '',
                  f"当前prompt /DeepSeek配置在natural49,880上的Full scan Precision="
                  f"{percentage(natural_full['reference_metrics']['precision'])}，Recall="
                  f"{percentage(natural_full['reference_metrics']['recall'])}，本身不满足原targets。"
                  '六组setting里的Random /NN final outputs也都不达targets。', '',
                  f"40k /0.1% pool只有40个reference positives，但DeepSeek返回yes的有"
                  f"{rare_metrics['tp'] + rare_metrics['fp']:,}条"
                  f"（{100*(rare_metrics['tp']+rare_metrics['fp'])/40000:.2f}%）。"
                  'Training positives在本实验中指已查询的DeepSeek yes，不等于reference positives；'
                  '不能把NN找到更多oracle positives解读为找到了同样多的真实toxic examples。', '',
                  '数据核验已确认row IDs /原text /reference labels正确对齐。少量error examples提示分类边界与reference标注可能有分歧，'
                  '但本轮没有用这些样本修改prompt或reference labels，也没有证明分歧的唯一成因。'
                  'Audit确认的是相对DeepSeek的结果，无法据此保证reference-level quality。'
                  '这组结果定位的是当前oracle configuration的限制，不是对所有toxicity models的结论。']
    lines += ['', '## 文件与核验', '',
              f'- [Row-level结果与arrays]({p.OUT.relative_to(p.ROOT).as_posix()}/)',
              f'- [Independent verification]({p.OUT.relative_to(p.ROOT).as_posix()}/verification.json)',
              f'- [Quality /cost图]({p.OUT.relative_to(p.ROOT).as_posix()}/quality-cost.png)',
              'Verification逐条重算request identity、token usage /CNY、LR coefficients对应的predictions、'
              'standalone metrics、audit row selection、final outputs及互斥stage costs。', '']
    (p.ROOT / report_name).write_text('\n'.join(lines))

    fig, axes = plt.subplots(len(settings), 3, figsize=(13, 3.2 * len(settings)), squeeze=False)
    colors = ['#087f8c', '#e88827']
    stages = ['training', 'routing', 'audit', 'fallback']
    stage_colors = ['#457b9d', '#e9a23b', '#8d6bb8', '#9ca3af']
    for row, (setting, manifest, full, summaries) in enumerate(settings):
        ax = axes[row, 0]
        for j, name in enumerate(['precision', 'recall']):
            vals = [r['lr_test_' + name + '_mean'] for r in summaries]
            ax.bar(np.arange(2) + (j-.5)*.32, [100*v if v is not None else np.nan for v in vals],
                   .32, label=name.title(), color=colors[j])
        ax.set_xticks(range(2), [f"{'Random' if r['method']=='random' else 'NN'}\n{r['trained_models']}/5 fit" for r in summaries])
        ax.set_title(f"{manifest['n']:,} rows, {manifest['prevalence']*100:.3g}% positives\nLR alone")
        ax.set_ylabel('Precision / Recall (%)'); ax.set_ylim(0, 105)
        if row == 0: ax.legend(frameon=False, fontsize=8)
        ax = axes[row, 1]
        for j, name in enumerate(['precision', 'recall']):
            vals = [full['reference_metrics'][name]] + [r['final_reference_' + name + '_mean'] for r in summaries]
            ax.bar(np.arange(3) + (j-.5)*.32, [100*v if v is not None else np.nan for v in vals],
                   .32, label=name.title(), color=colors[j])
        ax.set_xticks(range(3), ['Full scan', 'Random', 'NN']); ax.set_ylim(0, 105)
        ax.axhline(90, ls=':', color='#777777', lw=1); ax.set_title('Final query output')
        ax = axes[row, 2]
        ax.bar(0, full['total_cost_cny'], .6, color='#374151', label='Full scan')
        bottoms = np.zeros(2)
        for stage, color in zip(stages, stage_colors):
            values = np.array([r[stage + '_cost_cny_mean'] for r in summaries])
            ax.bar([1, 2], values, .6, bottom=bottoms, color=color, label=stage.title())
            bottoms += values
        ax.axhline(full['total_cost_cny'], ls=':', color='#777777', lw=1)
        for j, r in enumerate(summaries):
            ax.text(j+1, bottoms[j] + full['total_cost_cny']*.035,
                    f"{r['api_savings_fraction_mean']*100:.1f}% saved", ha='center', fontsize=8)
        ax.set_xticks(range(3), ['Full scan', 'Random', 'NN'])
        ax.set_ylabel('API cost (CNY)'); ax.set_ylim(0, full['total_cost_cny']*1.28)
        ax.set_title('API cost from recorded usage')
        if row == 0: ax.legend(frameon=False, fontsize=7, ncol=3, loc='upper left')
        for panel in axes[row]:
            panel.spines[['top', 'right']].set_visible(False)
            panel.grid(axis='y', alpha=.16); panel.set_axisbelow(True)
    fig.suptitle(title + ' | fixed budget 1,000, gate 0.030', fontsize=16)
    fig.text(.5, .008, f"LR evaluation: fixed 20,000 rows, {evaluation['prevalence']*100:.3g}% positives. "
             'Final output and cost: query pool. Local monetary cost excluded.', ha='center', fontsize=9)
    fig.tight_layout(rect=[0, .025, 1, .975])
    for extension in ['png', 'pdf']:
        fig.savefig(p.OUT / ('quality-cost.' + extension), dpi=160)
    plt.close(fig)
    print(p.ROOT / report_name)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('task', choices=['plant', 'toxic'])
    main(parser.parse_args().task)
