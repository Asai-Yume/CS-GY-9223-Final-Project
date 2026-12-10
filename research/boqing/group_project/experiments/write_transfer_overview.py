"""Build the concise cross-dataset status from verified experiment artifacts."""
import json

import plant_experiment as plant
import toxic_experiment as toxic


def main():
    tasks = [('DBpedia plant', plant), ('Toxic Conversations', toxic)]
    all_data = []
    total = {'unique_labeled_rows': 0, 'known_usage_cost_cny': 0., 'api_attempts': 0,
             'http_failures': 0, 'model_attempts': 0, 'fitted_models': 0,
             'policy_runs': 0, 'primary_policy_runs': 0}
    for label, p in tasks:
        verification = json.loads((p.OUT / 'verification.json').read_text())
        assert verification['passed']
        total['unique_labeled_rows'] += verification['real_unique_cached_responses']
        total['known_usage_cost_cny'] += verification['successful_api_cost_cny']
        total['api_attempts'] += verification['api_attempts']
        total['http_failures'] += verification['http_failures']
        for setting in p.SETTINGS:
            summary = json.loads((p.OUT / setting / 'summary.json').read_text())
            full = json.loads((p.OUT / setting / 'full-scan-summary.json').read_text())
            data = json.loads((p.DATA / setting / 'manifest.json').read_text())
            complete = json.loads((p.OUT / setting / 'evaluation-complete.json').read_text())
            main_rows = {r['method']: r for r in summary if r['execution'] == 'score_routing'}
            total['model_attempts'] += complete['model_attempts']
            total['fitted_models'] += sum(r['trained_models'] for r in main_rows.values())
            total['policy_runs'] += complete['policy_runs']
            total['primary_policy_runs'] += complete['primary_policy_runs']
            all_data.append({'dataset_task': label, 'setting': setting, 'data': data,
                             'full': full, 'methods': main_rows})
    lines = ['# Cross-dataset 初步结果：哪些地方省钱，哪些地方失败', '',
             '更新：2026-12-09。新增DBpedia plant与Toxic Conversations的真实实验已完成并核验。'
             '当前共有DBpedia（film /plant）与Civil Comments（toxic）两个dataset families；Jigsaw threat与Jev仍未接入。', '',
             '## 这轮做了什么', '',
             '- Plant：10k /50k，各跑1%和0.1% positives，共4个settings。',
             '- Toxic Conversations：natural10k与去重后的49,880；另跑10k /40k ×1% /0.1%，共6个settings。',
             '- 每组比较Full DeepSeek scan、Random LR、NN LR。Training budget固定1,000，LR /routing /audit沿用原配置。',
             '- 训练、选examples都由程序执行，没有human /Codex curator。Full scans是真实API调用；proxy policies使用真实cache回放，并按自己访问的rows计费。',
             '- 两个task各留20k独立evaluation，单独测LR；最终quality在完整query pool上测，不混为一项。', '',
             '## Plant：找到明确的payoff，也找到边界', '',
             '| Query rows / positives | Full scan CNY | Random CNY | NN CNY | NN API savings | NN final Precision / Recall | NN census |',
             '| --- | ---: | ---: | ---: | ---: | --- | ---: |']
    for entry in all_data:
        if entry['dataset_task'] != 'DBpedia plant': continue
        data, full, methods = entry['data'], entry['full'], entry['methods']
        nn, random = methods['nearest_neighbor'], methods['random']
        lines.append(f"| {data['n']:,} / {100*data['prevalence']:.1f}% | {full['total_cost_cny']:.4f} | "
                     f"{random['api_cost_cny_mean']:.4f} | {nn['api_cost_cny_mean']:.4f} | {100*nn['api_savings_fraction_mean']:.2f}% | "
                     f"{100*nn['final_reference_precision_mean']:.2f}% / {100*nn['final_reference_recall_mean']:.2f}% | {nn['census_count']}/100 |")
    lines += ['', '上表Random /NN +routing /audit的所有primary runs都满足原90% /90% targets。'
              '但“达标”不等于“省钱”：10k /0.1%中，NN每个seed都找到10个oracle positives，当前audit schedule仍检查了全表。'
              '50k /0.1%的NN平均省11.16%，其中40/100个runs仍为census，不能说每次都省。', '',
              '## Toxic Conversations：当前oracle先遇到quality限制', '',
              '| Query rows / reference positives | DeepSeek says yes | Full Precision / Recall | NN final Precision / Recall | NN nominal API savings | 达到P/R targets |',
              '| --- | ---: | --- | --- | ---: | ---: |']
    for entry in all_data:
        if entry['dataset_task'] != 'Toxic Conversations': continue
        data, full, nn = entry['data'], entry['full'], entry['methods']['nearest_neighbor']
        fm = full['reference_metrics']; oracle_yes = fm['tp'] + fm['fp']
        lines.append(f"| {data['n']:,} / {100*data['prevalence']:.3f}% | {oracle_yes:,} | "
                     f"{100*fm['precision']:.2f}% / {100*fm['recall']:.2f}% | "
                     f"{100*nn['final_reference_precision_mean']:.2f}% / {100*nn['final_reference_recall_mean']:.2f}% | "
                     f"{100*nn['api_savings_fraction_mean']:.2f}% | {nn['reference_quality_pass_count']}/100 |")
    lines += ['', '原text与labels对应关系已逐条核验。当前prompt /DeepSeek配置和dataset reference存在大量分歧，'
              '因此Full scan自身、Random、NN都不满足quality要求。几%的nominal savings不能写成成功payoff。', '',
              '尤其要区分：reference positives很rare，但DeepSeek可能仍大量回答yes。'
              'Sampler找到的“training positives”是DeepSeek的yes；audit保证也相对这个oracle。'
              '本轮没有根据坏结果修改task definition或选一个更好看的prompt。只有一条非yes/no格式异常用了明确文本边界的retry，'
              '保留原响应和额外费用，详见Toxic报告。', '',
              '## 对research question的支持', '',
              '现在已经有两种不同的failure evidence：plant展示了在当前audit schedule下，'
              'rare positives可能使certification消耗掉savings；Toxic展示了oracle与reference分歧很大时，'
              '通过oracle-relative audit也不能推出reference quality达标。'
              '所以最终结果应同时报告LR本身、最终quality、分阶段cost和oracle自身quality。', '',
              '这轮是固定budget1,000的transfer check，尚未在新tasks展开19档budget grid；'
              '不声称NN是所有tasks中的最优method，也不把这些API savings当作完整monetary savings。', '',
              '## 费用、核验与文件', '',
              f"- 新增真实labels：{total['unique_labeled_rows']:,}条unique query records。",
              f"- 新增已知API usage cost：¥{total['known_usage_cost_cny']:.6f}。Plant ¥9.506066；Toxic ¥8.535629。",
              f"- API attempts：{total['api_attempts']:,}。其中16次HTTP失败的billing unknown，按原ledger保守预留¥0.051756；"
              '1次format retry及原格式失败的usage均已计入上述已知费用。',
              f"- Model attempts：{total['model_attempts']}，fit成功{total['fitted_models']}；"
              f"policy replays：{total['policy_runs']:,}，其中primary {total['primary_policy_runs']:,}。失败runs未删除。",
              '- Data checks、LR coefficients /predictions、row-level final outputs、audit selections、stage costs均已独立核验。',
              '- Local compute没有完整计价；proxy cost使用recorded usage回放，live API缓存命中和latency可能不同。',
              '- 原Windows ZIP未重新打包；本次新结果在当前workspace与以下MD中。', '',
              '- [Plant详细报告](experiments/plant-payoff-report.md)',
              '- [Toxic详细报告](experiments/toxic-payoff-report.md)',
              '- [Plant图](experiments/artifacts/dbpedia-plant-payoff-v1/quality-cost.png)',
              '- [Toxic图](experiments/artifacts/toxic-conversations-payoff-v1/quality-cost.png)',
              '- [组员文件需求](cross-dataset-start.md)', '']
    (plant.ROOT.parent / 'cross-dataset-results.md').write_text('\n'.join(lines))
    summary = {'totals': total, 'settings': all_data,
               'future_confirmation_exclusions': {
                   'dbpedia_unique_previously_used_rows': 90575 + 70450,
                   'dbpedia_rule': 'Original90,575 film records plus50,450 new plant query rows and20,000 plant evaluation rows; exclude normalized text/title duplicates too.',
                   'toxic_unique_previously_used_rows': 49880 + 20000,
                   'toxic_rule': 'All49,880 query rows plus20,000 evaluation rows; exclude normalized full-text duplicates too.'}}
    (plant.ROOT / 'artifacts/cross-dataset-results-2026-12-09.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(total, ensure_ascii=False))


if __name__ == '__main__':
    main()
