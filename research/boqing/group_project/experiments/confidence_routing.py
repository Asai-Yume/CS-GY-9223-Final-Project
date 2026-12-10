"""Fixed raw-score rejection gate plus the existing audit, replayed without API calls."""
import sys
sys.path.insert(0, '/private/tmp/de-pilot-ml')
import csv
import json
import time
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

import deepseek_smoke as s
from diagnose_lr import load, passes
from pilot_scan import OUT
from proxy_pilot import metrics
from curation_prepare import DEST as CURATION, EVAL
from curation_study import audit_output

DEST = OUT/'confidence-routing-2026-12-08'
METHODS = ['random', 'nearest_neighbor', 'query_guided']
BUDGETS = [200, 500, 1000]
SEEDS = [11, 23, 37, 53, 71]
THRESHOLDS = [0., .01, .05, .1, .2, .5, 1.]
PRIMARY = {'method':'nearest_neighbor', 'budget':1000, 'threshold':.1}


def key_for(method, seed, budget, threshold):
    return f'{method}_{seed}_{budget}_t{threshold:g}'


def save_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def main():
    DEST.mkdir(exist_ok=True)
    plan={'created_at_utc':s.now(), 'primary_policy':PRIMARY, 'methods':METHODS,
          'budgets':BUDGETS, 'seeds':SEEDS, 'thresholds':THRESHOLDS,
          'proxy':'Same frozen MiniLM and selected training rows; LR C=10, class_weight=balanced.',
          'routing':'Keep paid training answers. Among unqueried rows, score >= threshold goes to DeepSeek; score < threshold is provisionally no. No automatic yes.',
          'audit':'Unchanged curation_study.audit_output: 5%,20%,50%,80%,100% checkpoints; same hypergeometric bounds / alpha=.005 per two-sided interval, targets .9/.9. Routed answers count as already paid, not free training labels.',
          'audit_target':'Certifies frozen pre-audit output relative to the cached DeepSeek oracle; reference-label quality reported separately.',
          'threshold_selection':'Primary threshold=.1 chosen before this replay; full grid is development sensitivity, not a free best-threshold deployment policy.',
          'multiplicity':'Audit bounds are per fixed policy. Selecting the best tested policy has no claimed post-selection95% guarantee; new confirmation or simultaneous bounds would be required.',
          'calibration':'No probability calibration is fitted; score .1 is not a verified10% film probability.',
          'cost':'Historical CNY token valuation of unique training + routing + audit + fallback rows; all local overhead unpriced. Enumeration cost is research cost, not repeated deployment billing.',
          'reused_20k':'Existing official-test scores used only for exploratory gate coverage / missed-reference-film diagnostic. No new oracle predictions, no gold-as-LLM substitution, no final pipeline quality or cost claim on20k.',
          'new_api_calls':0, 'fresh_confirmation':False}
    if not (DEST/'plan.json').exists():
        s.save(DEST/'plan.json', plan)
    rows, _, X, oracle, reference, costs = load()
    old_records={(r['method'],r['seed'],r['budget']):r for r in json.loads((CURATION/'results.json').read_text())['records']}
    old_arrays=np.load(CURATION/'row-level-results.npz')
    test_rows=s.jsonl(EVAL/'inputs.jsonl')
    test_ref={r['row_id']:r['reference_label'] for r in s.jsonl(EVAL/'reference-labels.jsonl')}
    test_y=np.array([test_ref[r['row_id']] for r in test_rows])
    records=[]; masks={}; model_arrays={}; gate_test=[]; baseline_checks=0
    with threadpool_limits(limits=1):
        for method in METHODS:
            for seed in SEEDS:
                for budget in BUDGETS:
                    prefix=f'{method}_{seed}_{budget}'
                    train=old_arrays[prefix+'_train']
                    old=old_records[method,seed,budget]
                    trained=np.zeros(len(X),dtype=bool);trained[train]=True
                    started=time.perf_counter()
                    score=None; convergence=False
                    if not old['one_class']:
                        with warnings.catch_warnings(record=True) as caught:
                            warnings.simplefilter('always',ConvergenceWarning)
                            model=LogisticRegression(C=10,class_weight='balanced',solver='lbfgs',max_iter=1000)
                            model.fit(X[train],oracle[train]);score=model.predict_proba(X)[:,1]
                        convergence=any(issubclass(w.category,ConvergenceWarning) for w in caught)
                        original=(score>=.5).astype(int);original[train]=oracle[train]
                        assert metrics(original,reference)==old['pre_query_reference_metrics']
                        original_audit,_,_=audit_output(original,train,oracle,reference,costs,seed,budget)
                        for field in ['unique_oracle_labels','audit_pass','final_reference_metrics']:
                            assert original_audit[field]==old['audit'][field]
                        assert abs(original_audit['logical_api_cost_cny']-old['audit']['logical_api_cost_cny'])<1e-12
                        model_arrays[prefix+'_score']=score
                    baseline_checks+=1
                    fit_seconds=time.perf_counter()-started
                    model_arrays[prefix+'_train']=train
                    for threshold in THRESHOLDS:
                        started=time.perf_counter()
                        routing=np.zeros(len(X),dtype=bool)
                        if score is None:
                            # No trainable classifier: use full fallback and retain failed run.
                            known=np.ones(len(X),dtype=bool);output=oracle.copy()
                            audited=np.zeros(len(X),dtype=bool);fallback=~trained
                            pre=None;pre_oracle=None
                            audit={'audit_pass':False,'fallback':True,'looks':[],
                                   'unique_oracle_labels':len(X),'logical_api_cost_cny':float(costs.sum()),
                                   'api_savings_fraction':0.,'api_margin_cny':0.,
                                   'final_reference_metrics':metrics(output,reference)}
                            skipped=np.zeros(len(X),dtype=bool)
                        else:
                            routing=(~trained)&(score>=threshold)
                            initial=trained|routing
                            skipped=~initial
                            prediction=np.zeros(len(X),dtype=int)
                            # The gate is frozen before these answers are revealed.
                            prediction[initial]=oracle[initial]
                            pre=metrics(prediction,reference);pre_oracle=metrics(prediction,oracle)
                            audit,output,known=audit_output(prediction,np.flatnonzero(initial),oracle,reference,costs,seed,budget)
                            audit['initial_known_labels']=audit.pop('training_labels')
                            rejected=np.flatnonzero(skipped)
                            order=np.random.default_rng(np.random.SeedSequence([seed,budget,1])).permutation(rejected)
                            audited=np.zeros(len(X),dtype=bool)
                            audited[order[:audit['audit_labels']]]=True
                            fallback=known&(~initial)&(~audited)
                            assert np.array_equal(known,trained|routing|audited|fallback)
                        mask_name=key_for(method,seed,budget,threshold)
                        for name,mask in [('routing',routing),('audit',audited),('fallback',fallback),('known',known),('output',output.astype(bool))]:
                            masks[mask_name+'_'+name]=np.packbits(mask)
                        stage_masks=[trained,routing,audited,fallback]
                        assert np.all(sum(m.astype(int) for m in stage_masks)<=1)
                        paid=float(costs[known].sum())
                        row={'method':method,'seed':seed,'budget':budget,'threshold':threshold,
                             'primary_policy':method==PRIMARY['method'] and budget==PRIMARY['budget'] and threshold==PRIMARY['threshold'],
                             'one_class':old['one_class'],'training_positives':int(oracle[train].sum()),
                             'training_labels':budget,'routing_labels':int(routing.sum()),
                             'audit_labels':int(audited.sum()),'fallback_labels':int(fallback.sum()),
                             'unique_oracle_labels':int(known.sum()),'auto_no_before_audit':int(skipped.sum()),
                             'auto_no_after_audit':int((~known).sum()),
                             'pre_reference_metrics':pre,'pre_oracle_metrics':pre_oracle,
                             'pre_skipped_oracle_positives':int(oracle[skipped].sum()) if score is not None else None,
                             'pre_skipped_reference_positives':int(reference[skipped].sum()) if score is not None else None,
                             'final_reference_metrics':metrics(output,reference),
                             'final_oracle_metrics':metrics(output,oracle),
                             'final_reference_quality_pass':passes(metrics(output,reference)),
                             'audit_pass':audit['audit_pass'],'fallback':audit['fallback'],'audit_looks':audit['looks'],
                             'training_cost_cny':float(costs[trained].sum()),
                             'routing_cost_cny':float(costs[routing].sum()),
                             'audit_cost_cny':float(costs[audited].sum()),
                             'fallback_cost_cny':float(costs[fallback].sum()),
                             'logical_api_cost_cny':paid,'api_savings_fraction':1-paid/float(costs.sum()),
                             'api_margin_cny':float(costs.sum())-paid,
                             'old_proxy_api_cost_cny':old['audit']['logical_api_cost_cny'],
                             'old_proxy_unique_labels':old['audit']['unique_oracle_labels'],
                             'old_proxy_audit_pass':old['audit']['audit_pass'],
                             'fit_and_baseline_check_seconds':fit_seconds,
                             'routing_audit_replay_seconds':time.perf_counter()-started,
                             'convergence_warning':convergence,'new_api_calls':0}
                        assert sum(row[k] for k in ['training_labels','routing_labels','audit_labels','fallback_labels'])==row['unique_oracle_labels']
                        assert abs(sum(row[k] for k in ['training_cost_cny','routing_cost_cny','audit_cost_cny','fallback_cost_cny'])-paid)<1e-12
                        records.append(row)
                        if score is not None:
                            test_score=old_arrays[prefix+'_test_scores']
                            sent=test_score>=threshold
                            missed=int(test_y[~sent].sum())
                            gate_test.append({'method':method,'seed':seed,'budget':budget,'threshold':threshold,
                                'test_n':len(sent),'auto_no':int((~sent).sum()),'would_route_to_llm':int(sent.sum()),
                                'reference_films_discarded':missed,'candidate_reference_recall':1-missed/int(test_y.sum()),
                                'actual_llm_calls':0,'final_pipeline_precision':None,'final_pipeline_recall':None,
                                'interpretation':'Reused test gate-only diagnostic; routed answers not available.'})
                print('Completed routing',method,'seed',seed,flush=True)
    s.save(DEST/'results.json',{'created_at_utc':s.now(),'records':records,
           'baseline_policies_reproduced':baseline_checks,'new_api_calls':0,
           'scope':'Development cache replay; primary threshold predeclared; no fresh query confirmation.'})
    np.savez_compressed(DEST/'policy-masks.npz',**masks)
    np.savez_compressed(DEST/'model-scores-and-training.npz',**model_arrays)
    scalar_keys=[k for k,v in records[0].items() if not isinstance(v,(dict,list))]
    scalar_keys=[k for k in scalar_keys if not k.endswith('_metrics')]
    flat=[]
    for r in records:
        v={k:r[k] for k in scalar_keys}
        for prefix in ['pre_reference','final_reference','final_oracle']:
            metric=r[prefix+'_metrics'] or {}
            for k in ['tp','fp','fn','tn','precision','recall','f1']:
                v[prefix+'_'+k]=metric.get(k)
        flat.append(v)
    save_csv(DEST/'per-run.csv',flat)
    save_csv(DEST/'reused-20k-gate-only.csv',gate_test)
    summaries=[]
    for method in METHODS:
        for budget in BUDGETS:
            for threshold in THRESHOLDS:
                group=[r for r in records if r['method']==method and r['budget']==budget and r['threshold']==threshold]
                avg=lambda name:float(np.mean([r[name] for r in group]))
                rec={'method':method,'budget':budget,'threshold':threshold,
                     'trainable':sum(not r['one_class'] for r in group),
                     'audit_passes':sum(r['audit_pass'] for r in group),
                     'runs_with_api_savings':sum(r['api_savings_fraction']>1e-12 for r in group),
                     'final_quality_passes':sum(r['final_reference_quality_pass'] for r in group)}
                for name in ['training_labels','routing_labels','audit_labels','fallback_labels','unique_oracle_labels',
                             'auto_no_before_audit','auto_no_after_audit','training_cost_cny','routing_cost_cny','audit_cost_cny',
                             'fallback_cost_cny','logical_api_cost_cny','api_savings_fraction','api_margin_cny','old_proxy_api_cost_cny']:
                    rec['mean_'+name]=avg(name)
                for name in ['precision','recall']:
                    rec['final_reference_'+name+'_mean']=float(np.mean([r['final_reference_metrics'][name] for r in group]))
                    rec['final_reference_'+name+'_min']=min(r['final_reference_metrics'][name] for r in group)
                    rec['final_reference_'+name+'_max']=max(r['final_reference_metrics'][name] for r in group)
                summaries.append(rec)
    s.save(DEST/'summary.json',summaries);save_csv(DEST/'summary.csv',summaries)
    print(json.dumps([r for r in summaries if r['budget']==1000 and r['threshold']==.1],indent=2))


if __name__=='__main__':
    main()
