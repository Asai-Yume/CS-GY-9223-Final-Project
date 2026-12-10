"""Export readable run counts and errors from frozen results; no fitting or API calls."""
import csv
import json
import statistics
from pathlib import Path

import numpy as np
from curation_prepare import DEST, EVAL
import deepseek_smoke as s
from proxy_pilot import metrics

NAMES = {'random':'Random', 'nearest_neighbor':'NN', 'cluster_bandit':'Cluster-bandit',
         'query_guided':'Query-guided', 'ai_curated_then_random':'AI100 + Random',
         'ai_curated_then_nn':'AI100 + NN'}


def write_csv(path, records):
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]))
        writer.writeheader(); writer.writerows(records)


def pct(value):
    return 'N/A' if value is None else f'{value*100:.2f}%'


def main():
    results=json.loads((DEST/'results.json').read_text())['records']
    flat=[]
    for r in results:
        m=r['test_metrics'] or {}; a=r['audit']; pre=r['pre_query_reference_metrics'] or {}
        row={'method':r['method'],'seed':r['seed'],'training_budget':r['budget'],
             'training_oracle_positives':r['training_oracle_positives'],
             'training_reference_positives':r['training_reference_positives'],
             'model_trained':not r['one_class'],'test_n':20000,'test_reference_positives':200,
             'test_predicted_positives':m.get('tp',0)+m.get('fp',0) if m else None,
             'test_tp':m.get('tp'),'test_fp':m.get('fp'),'test_fn':m.get('fn'),'test_tn':m.get('tn'),
             'test_precision':m.get('precision'),'test_recall':m.get('recall'),
             'test_f1':m.get('f1'),'test_fpr':m.get('fpr'),
             'test_joint90_pass':bool(m and m['precision'] is not None and m['precision']>=.9 and m['recall']>=.9),
             'test_status':'no_model_one_training_class' if r['one_class'] else ('no_predicted_positives' if m['precision'] is None else 'evaluated'),
             'training_api_cost_cny':r['training_api_cost_cny'],'dev_query_n':10000,
             'dev_pre_query_precision':pre.get('precision'),'dev_pre_query_recall':pre.get('recall'),
             'dev_audit_pass':a['audit_pass'],'dev_fallback':a['fallback'],
             'dev_training_labels':a['training_labels'],'dev_audit_labels':a['audit_labels'],
             'dev_fallback_remaining_labels':a['fallback_remaining_labels'],
             'dev_unique_oracle_labels':a['unique_oracle_labels'],
             'dev_proxy_decisions_retained':a['proxy_decisions_retained'],
             'dev_logical_api_cost_cny':a['logical_api_cost_cny'],
             'dev_api_savings_fraction':a['api_savings_fraction'],
             'dev_final_precision':a['final_reference_metrics']['precision'],
             'dev_final_recall':a['final_reference_metrics']['recall']}
        if m:
            assert m['tp']+m['fn']==200 and m['fp']+m['tn']==19800
            assert abs(m['recall']-m['tp']/200)<1e-12
            if m['precision'] is not None:
                assert abs(m['precision']-m['tp']/(m['tp']+m['fp']))<1e-12
        flat.append(row)
    write_csv(DEST/'per-run-metrics.csv',flat)
    write_csv(DEST/'budget1000-per-run.csv',[r for r in flat if r['training_budget']==1000])

    aggregates=[]
    for method in NAMES:
        for budget in [100,200,500,1000]:
            group=[r for r in flat if r['method']==method and r['training_budget']==budget]
            out={'method':method,'training_budget':budget,'runs':len(group),
                 'model_trained_n':sum(r['model_trained'] for r in group),
                 'no_model_n':sum(not r['model_trained'] for r in group),
                 'no_predicted_positives_n':sum(r['test_status']=='no_predicted_positives' for r in group),
                 'training_positives_min':min(r['training_oracle_positives'] for r in group),
                 'training_positives_max':max(r['training_oracle_positives'] for r in group)}
            for field in ['test_tp','test_fp','test_fn','test_tn','test_precision','test_recall','test_f1']:
                values=[r[field] for r in group if r[field] is not None]
                out[field+'_n']=len(values)
                out[field+'_mean']=statistics.mean(values) if values else None
                out[field+'_min']=min(values) if values else None
                out[field+'_max']=max(values) if values else None
            aggregates.append(out)
    write_csv(DEST/'detailed-summary.csv',aggregates)

    test_rows=s.jsonl(EVAL/'inputs.jsonl')
    refs={r['row_id']:r for r in s.jsonl(EVAL/'reference-labels.jsonl')}
    y=np.array([refs[r['row_id']]['reference_label'] for r in test_rows])
    arrays=np.load(DEST/'row-level-results.npz')
    errors=[]
    for r in results:
        if r['budget']!=1000:
            continue
        score=arrays[f"{r['method']}_{r['seed']}_1000_test_scores"]
        prediction=(score>=.5).astype(int)
        assert metrics(prediction,y)==r['test_metrics']
        for i in np.flatnonzero(prediction!=y):
            row=test_rows[i]
            errors.append({'method':r['method'],'seed':r['seed'],'training_budget':1000,
                'row_id':row['row_id'],'error_type':'FP' if prediction[i] else 'FN',
                'reference_label':int(y[i]),'predicted_label':int(prediction[i]),
                'lr_score':float(score[i]),'source_class':refs[row['row_id']]['source_class'],
                'title':row['text'].split('\n',1)[0].removeprefix('Title: '),'text':row['text']})
    write_csv(DEST/'budget1000-errors.csv',errors)

    relative='artifacts/dbpedia-film-10k-p001-v1/curation-study-2026-12-08/'
    lines=['# Sampling comparison：详细数据','',
        '这份明细从冻结的 results / row-level scores 导出，没有重新训练或调用 API。', '',
        '**两个 populations 分开：**下文 quality 全部来自新的20,000条 official-test records，含200条 reference films、19,800条 non-films。Training examples 来自旧10k pool。CSV 中 `dev_` 开头的 cost / audit 字段属于旧10k query，不属于新20k。','',
        '相同 LR、C=10、threshold=.5；每个 budget / method 有5个 seeds（11、23、37、53、71）。Seed 是随机选择过程的编号，各次使用同一批 test data；不是5个独立 datasets。AI variants 共用同一组 AI100，只有后续补充和 audit 的随机性不同。','',
        '## 1. 字段怎么看','',
        '- Training yes：所选 training examples 中 DeepSeek 判 yes 的数量，不能与 test 找到的电影混为一谈。',
        '- TP：正确找到的 reference films；FN：漏掉的 reference films；每次 TP + FN = 200。',
        '- FP：把 reference non-films 当电影报出；TN：正确排除的 non-films；每次 FP + TN = 19,800。',
        '- Precision = TP / (TP + FP)；recall = TP / 200；F1 = 2TP / (2TP + FP + FN)。',
        '- 原表的 precision / recall / F1 是逐次算好后再取 mean，未把5次 predictions 合在一起计分。Mean counts 出现小数是平均次数，不是半条 record。','',
        '## 2. Budget1000：5次平均及范围','',
        '| Method | Training yes range | Mean TP | Mean FP | Mean FN | Mean precision | Mean recall | Precision range | Recall range |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |']
    for a in aggregates:
        if a['training_budget']!=1000:continue
        lines.append(f"| {NAMES[a['method']]} | {a['training_positives_min']}–{a['training_positives_max']} | {a['test_tp_mean']:.1f} | {a['test_fp_mean']:.1f} | {a['test_fn_mean']:.1f} | {pct(a['test_precision_mean'])} | {pct(a['test_recall_mean'])} | {pct(a['test_precision_min'])}–{pct(a['test_precision_max'])} | {pct(a['test_recall_min'])}–{pct(a['test_recall_max'])} |")
    lines+=['','AI100 + Random 在此 budget 表示 AI挑100条、Random补900条；AI100 + NN 同理。Range 是5次的 observed min/max，不是 confidence interval。','',
            '## 3. Budget1000：全部30次整数计数','']
    for method in NAMES:
        lines+=[f'### {NAMES[method]}','',
                '| Seed | Training yes | TP 找到 | FP 误报 | FN 漏掉 | TN 排除 | Precision | Recall | F1 |',
                '| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
        for r in flat:
            if r['method']!=method or r['training_budget']!=1000:continue
            lines.append(f"| {r['seed']} | {r['training_oracle_positives']} | {r['test_tp']} | {r['test_fp']} | {r['test_fn']} | {r['test_tn']} | {pct(r['test_precision'])} | {pct(r['test_recall'])} | {pct(r['test_f1'])} |")
        lines+=['']
    lines+=['## 4. Training budget 从100增加到1000','',
            '**N/A 的规则：**只有一种 training label 时不能训练，保留为 no model；能训练但没有报出任何电影时，precision=N/A，recall=0。各项 mean 只平均该项有定义的结果，下面明确列分母。没有把 N/A 当作0%或100%。','',
            '| Method | Budget | 可训练 /5 | 有定义 precision /5 | Training yes range | Mean precision | Mean recall |',
            '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for a in aggregates:
        lines.append(f"| {NAMES[a['method']]} | {a['training_budget']} | {a['model_trained_n']}/5 | {a['test_precision_n']}/5 | {a['training_positives_min']}–{a['training_positives_max']} | {pct(a['test_precision_mean'])} | {pct(a['test_recall_mean'])} |")
    lines+=['','例如 Random、budget100 的 precision mean=92.86%，实际只来自2个有预测 positives 的 runs；另2个训练出的模型没有报出电影，还有1个不能训练。其可训练 runs 的 mean recall 只有0.88%。因此该高 precision 数字不能理解为一个可靠的方法。Budget1000 的所有30次都可训练，所有 precision 均有定义。','',
            '## 5. NN、seed11 的具体错误','',
            '此 run 为 TP185、FP56、FN15、TN19744。下面展示 FP 中 score 最高的4条和 FN 中 score 最低的4条，属于预先说明的极端错误示例，不是随机 error sample。Score 是 LR 输出的分数，不是已验证的正确概率。','',
            '| Type | Title | Reference class | LR score |',
            '| --- | --- | --- | ---: |']
    example_errors=[e for e in errors if e['method']=='nearest_neighbor' and e['seed']==11]
    for kind in ['FP','FN']:
        chosen=sorted([e for e in example_errors if e['error_type']==kind],key=lambda e:e['lr_score'],reverse=kind=='FP')[:4]
        for e in chosen:
            lines.append(f"| {kind} | {e['title'].replace('|','/')} | {e['source_class']} | {e['lr_score']:.4f} |")
    lines+=['','## 6. 完整数据文件','',
        f'- [全部120次的 counts、quality、status，以及分开的 development cost ledger]({relative}per-run-metrics.csv)',
        f'- [Budget1000 的30次结果]({relative}budget1000-per-run.csv)',
        f'- [按 method / budget 汇总，附每个 metric 的有效分母与范围]({relative}detailed-summary.csv)',
        f'- [Budget1000 全部30次的 FP / FN，含原文、row ID、reference 与 score]({relative}budget1000-errors.csv)',
        f'- [原始结构化结果]({relative}results.json)',
        f'- [原始 row-level arrays]({relative}row-level-results.npz)','',
        'CSV 的 precision / recall / F1 / FPR 以0–1保存；本文用百分比显示。Errors CSV 一行是一个 method / seed / row 的错误，同一 record 在不同方法或 seeds 下可能重复出现。不能把这些行数理解为同样多的独立错误 records。','',
        '本次展开只读取已有 results 与 scores；未调整训练、threshold、method 或 reference labels，也未进行新的 evaluation-based tuning。']
    report=Path(__file__).resolve().parent/'curation-detailed-results.md'
    report.write_text('\n'.join(lines)+'\n')
    s.save(DEST/'detail-export-validation.json',{'run_rows':len(flat),'budget1000_rows':sum(r['training_budget']==1000 for r in flat),
           'aggregate_rows':len(aggregates),'error_rows':len(errors),'trained_runs':sum(r['model_trained'] for r in flat),
           'no_model_runs':sum(not r['model_trained'] for r in flat),
           'undefined_precision_trained_runs':sum(r['test_status']=='no_predicted_positives' for r in flat),
           'test_counts_metrics_reconciled':True,'budget1000_scores_reconciled':True,
           'new_model_fits':0,'new_api_calls':0})
    print(json.dumps({'report':str(report),'run_rows':len(flat),'errors':len(errors)},ensure_ascii=False))
    print('\n'.join(lines[lines.index('## 2. Budget1000：5次平均及范围'):lines.index('## 3. Budget1000：全部30次整数计数')]))


if __name__=='__main__':
    main()
