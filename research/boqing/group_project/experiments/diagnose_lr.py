"""Offline development diagnostics; no external requests and no final-test claims."""
import sys
sys.path.insert(0, '/private/tmp/de-pilot-ml')
from collections import Counter
import csv
import json
import math
from pathlib import Path
import time
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

import deepseek_smoke as s
from pilot_scan import OUT
from proxy_pilot import interval, metrics

DEST=OUT/'lr-diagnosis-2026-12-08'
SEEDS=[11,23,37,53,71]
CS=[.1,1.,10.,100.]
BUDGETS=[200,500,1000,2500,5000]


def load():
    rows=s.jsonl(OUT/'inputs.jsonl')
    labels={r['row_id']:r for r in s.jsonl(OUT/'reference-labels.jsonl')}
    records={r['row_id']:r for p in (OUT/'cache').glob('*.json') for r in [json.loads(p.read_text())]}
    X=np.load(OUT/'embeddings.npy')
    oracle=np.array([records[r['row_id']]['prediction'] for r in rows])
    gold=np.array([labels[r['row_id']]['reference_label'] for r in rows])
    costs=np.array([records[r['row_id']]['cost_cny'] for r in rows])
    assert s.digest(rows)==json.loads((OUT/'embedding-config.json').read_text())['inputs_sha256']
    assert X.shape==(10000,384) and np.isfinite(X).all()
    assert np.allclose(np.linalg.norm(X,axis=1),1,atol=1e-5)
    return rows,labels,X,oracle,gold,costs


def passes(m):
    return m['precision'] is not None and m['recall'] is not None and m['precision']>=.9 and m['recall']>=.9


def threshold_diagnostic(scores,train,oracle,target):
    """Optimistic full-pool threshold scan, never used as a certified policy."""
    unknown=np.ones(len(scores),dtype=bool);unknown[train]=False
    ordered=np.flatnonzero(unknown)
    ordered=ordered[np.argsort(-scores[ordered],kind='stable')]
    fixed_positive=train[oracle[train]==1]
    fixed_tp=int(target[fixed_positive].sum())
    tp=np.r_[fixed_tp,fixed_tp+np.cumsum(target[ordered])]
    predicted=len(fixed_positive)+np.arange(len(ordered)+1)
    precision=np.divide(tp,predicted,out=np.zeros_like(tp,dtype=float),where=predicted>0)
    recall=tp/target.sum()
    thresholds=np.r_[np.nextafter(scores[ordered[0]],np.inf),scores[ordered]]
    # Include entire equal-score groups, matching an actual >= threshold rule.
    # Also include predicting no unknown row positive (all answers from training).
    ends=np.r_[0,np.flatnonzero(np.diff(scores[ordered])!=0)+1,len(ordered)]
    valid=ends[(precision[ends]>=.9)&(recall[ends]>=.9)]
    at_recall=ends[recall[ends]>=.9]
    best=int(at_recall[np.argmax(precision[at_recall])]) if len(at_recall) else None
    return {'joint_target_possible':bool(len(valid)),
            'best_precision_at_recall90':float(precision[best]) if best is not None else None,
            'best_threshold_at_recall90':float(thresholds[best]) if best is not None else None,
            'best_recall_at_that_threshold':float(recall[best]) if best is not None else None,
            'feasible_threshold_low':float(thresholds[valid[-1]]) if len(valid) else None,
            'feasible_threshold_high':float(thresholds[valid[0]]) if len(valid) else None,
            'interpretation':'Full-pool-label diagnostic upper envelope, not a deployable threshold selection or independent test.'}


def audit(pred,train,oracle,gold,costs,seed,budget):
    known=np.zeros(len(pred),dtype=bool);known[train]=True
    plus=np.flatnonzero((~known)&(pred==1));minus=np.flatnonzero((~known)&(pred==0))
    plus=np.random.default_rng(np.random.SeedSequence([seed,budget,0])).permutation(plus)
    minus=np.random.default_rng(np.random.SeedSequence([seed,budget,1])).permutation(minus)
    K=int(oracle[train].sum());looks=[];accepted=False
    for fraction in [.05,.2,.5,.8,1.]:
        p=plus[:math.ceil(len(plus)*fraction)];m=minus[:math.ceil(len(minus)*fraction)]
        known[p]=True;known[m]=True
        lp,_=interval(len(plus),len(p),int(oracle[p].sum()))
        _,um=interval(len(minus),len(m),int(oracle[m].sum()))
        precision=(K+lp)/(K+len(plus)) if K+len(plus) else 0
        recall=(K+lp)/(K+lp+um) if K+lp+um else 0
        looks.append({'fraction':fraction,'precision_lower':precision,'recall_lower':recall,
                      'labels_so_far':int(known.sum())})
        if precision>=.9 and recall>=.9:
            accepted=True;break
    output=pred.copy()
    if accepted:output[known]=oracle[known]
    else:known[:]=True;output=oracle.copy()
    return {'audit_pass':accepted,'fallback':not accepted,'looks':looks,
            'unique_oracle_labels':int(known.sum()),'logical_api_cost_cny':float(costs[known].sum()),
            'api_savings_fraction':float(1-costs[known].sum()/costs.sum()),
            'final_reference_metrics':metrics(output,gold)}


def fit_record(X,oracle,gold,costs,train,seed,budget,C,sampler='random'):
    rec={'sampler':sampler,'seed':seed,'budget':budget,'C':C,'threshold':.5,
         'training_positives':int(oracle[train].sum()),'one_class':np.unique(oracle[train]).size<2}
    if rec['one_class']:return rec,None,None
    started=time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always',ConvergenceWarning)
        model=LogisticRegression(C=C,class_weight='balanced',solver='lbfgs',max_iter=1000)
        model.fit(X[train],oracle[train])
    score=model.predict_proba(X)[:,1]
    unknown=np.ones(len(score),dtype=bool);unknown[train]=False
    pred=(score>=.5).astype(int);pred[train]=oracle[train]
    rec.update({'fit_inference_seconds':time.perf_counter()-started,
        'convergence_warning':any(issubclass(w.category,ConvergenceWarning) for w in caught),
        'n_iter':int(model.n_iter_[0]),'coefficient_norm':float(np.linalg.norm(model.coef_)),
        'intercept':float(model.intercept_[0]),
        'training_model_oracle_metrics':metrics((score[train]>=.5).astype(int),oracle[train]),
        'pre_reference_metrics':metrics(pred,gold),'pre_oracle_metrics':metrics(pred,oracle),
        'unqueried_reference_metrics':metrics((score[unknown]>=.5).astype(int),gold[unknown]),
        'unqueried_oracle_average_precision':float(average_precision_score(oracle[unknown],score[unknown])),
        'oracle_threshold_diagnostic':threshold_diagnostic(score,train,oracle,oracle),
        'reference_threshold_diagnostic':threshold_diagnostic(score,train,oracle,gold),
        'unknown_positive_score_quantiles':np.quantile(score[unknown&(oracle==1)],[0,.25,.5,.75,1]).tolist(),
        'unknown_negative_score_quantiles':np.quantile(score[unknown&(oracle==0)],[0,.25,.5,.75,.99,1]).tolist(),
        'audit':audit(pred,train,oracle,gold,costs,seed,budget)})
    return rec,score,pred


def main():
    DEST.mkdir(exist_ok=True)
    s.save(DEST/'diagnostic-plan.json',{'date':'2026-12-08','Cs':CS,'budgets':BUDGETS,'seeds':SEEDS,
        'selection':'Matched original random trajectories; only C changes within a budget.',
        'threshold':.5,'score_threshold_sweep':'Uses full development-pool labels as optimistic diagnosis only.',
        'no_new_api_calls':True,'confirmatory_claims':False,
        'audit':'Original unchanged frozen-output protocol, with selected-policy confirmation still required.'})
    rows,labels,X,oracle,gold,costs=load()
    original={(r['seed'],r['training_budget']):r for r in json.loads((OUT/'random-lr-results.json').read_text())['policies']}
    results=[];example=[];reproduced=0
    with threadpool_limits(limits=1):
        for seed in SEEDS:
            trajectory=np.random.default_rng(seed).permutation(len(rows))
            for budget in BUDGETS:
                train=trajectory[:budget]
                for C in CS:
                    rec,score,pred=fit_record(X,oracle,gold,costs,train,seed,budget,C)
                    if C==1 and budget in [200,500,1000]:
                        old=original[(seed,budget)]
                        if rec['one_class']:assert old['one_class_fallback']
                        else:
                            assert rec['pre_reference_metrics']==old['pre_audit_reference_metrics']
                            assert rec['audit']['audit_pass']==old['audit_pass']
                            assert rec['audit']['unique_oracle_labels']==old['unique_oracle_labels']
                        reproduced+=1
                    if seed==11 and budget==1000 and C==1:
                        in_train=set(train.tolist())
                        for i in np.flatnonzero(pred!=gold):
                            example.append({'row_id':rows[i]['row_id'],'source_class':labels[rows[i]['row_id']]['source_class'],
                                'score':float(score[i]),'reference':int(gold[i]),'oracle':int(oracle[i]),
                                'prediction':int(pred[i]),'is_training_row':i in in_train,'text':rows[i]['text']})
                        np.savez_compressed(DEST/'seed11-b1000-c1-scores.npz',scores=score,train=train,oracle=oracle,gold=gold)
                    results.append(rec)
            print('Diagnosed seed',seed,flush=True)
    s.save(DEST/'grid-results.json',{'records':results,'original_policies_reproduced':reproduced,
        'embedding_alignment_norm_and_finiteness':'passed','new_api_calls':0,'scope':'Development diagnostics, not final confirmation.'})
    s.save(DEST/'baseline-error-examples.json',example)
    summary=[]
    for budget in BUDGETS:
        for C in CS:
            rs=[r for r in results if r['budget']==budget and r['C']==C]
            trained=[r for r in rs if not r['one_class']]
            record={'budget':budget,'C':C,'trainable':len(trained),
                'fixed_threshold_reference_pass':sum(passes(r['pre_reference_metrics']) for r in trained),
                'fixed_threshold_oracle_pass':sum(passes(r['pre_oracle_metrics']) for r in trained),
                'oracle_any_threshold_possible':sum(r['oracle_threshold_diagnostic']['joint_target_possible'] for r in trained),
                'reference_any_threshold_possible':sum(r['reference_threshold_diagnostic']['joint_target_possible'] for r in trained),
                'audit_pass':sum(r['audit']['audit_pass'] for r in trained),
                'mean_api_savings_including_oneclass':sum(r['audit']['api_savings_fraction'] for r in trained)/len(rs),
                'convergence_warnings':sum(r['convergence_warning'] for r in trained)}
            summary.append(record)
    s.save(DEST/'grid-summary.json',summary)
    with (DEST/'grid-summary.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(summary[0]));writer.writeheader();writer.writerows(summary)
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
