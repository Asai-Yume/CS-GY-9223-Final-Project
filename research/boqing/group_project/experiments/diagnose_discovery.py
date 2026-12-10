"""Matched NN discovery and training-label ablations; all labels from existing cache."""
import sys
sys.path.insert(0,'/private/tmp/de-pilot-ml')
from collections import Counter
import json
import time
import numpy as np
from threadpoolctl import threadpool_limits
from diagnose_lr import DEST,SEEDS,CS,load,fit_record,audit,passes
import deepseek_smoke as s


def nn_trajectory(X,query,seed,max_budget=1000):
    rng=np.random.default_rng(seed)
    initial=rng.permutation(len(X))[:100]
    selected=initial.tolist();observed=query(initial)
    known=np.zeros(len(X),dtype=bool);known[initial]=True
    best=np.full(len(X),-np.inf)
    anchors=initial[observed==1]
    if len(anchors):best=np.max(X@X[anchors].T,axis=1)
    trace=[{'budget':100,'positives':int(observed.sum())}]
    positives=int(observed.sum())
    while len(selected)<max_budget:
        available=np.flatnonzero(~known)
        if not len(anchors):
            batch=rng.choice(available,size=10,replace=False)
        else:
            global_rows=rng.choice(available,size=2,replace=False)
            score=best.copy();score[known]=-np.inf;score[global_rows]=-np.inf
            local_rows=np.argsort(-score,kind='stable')[:8]
            batch=np.r_[global_rows,local_rows]
        assert len(set(batch.tolist()))==10 and not known[batch].any()
        labels=query(batch)
        selected.extend(batch.tolist());known[batch]=True
        new_anchors=batch[labels==1]
        if len(new_anchors):
            best=np.maximum(best,np.max(X@X[new_anchors].T,axis=1))
            anchors=np.r_[anchors,new_anchors]
        positives+=int(labels.sum());trace.append({'budget':len(selected),'positives':positives})
    assert len(selected)==max_budget and len(set(selected))==max_budget
    return np.array(selected),trace


def main():
    rows,labels,X,oracle,gold,costs=load()
    s.save(DEST/'discovery-diagnostic-plan.json',{'samplers':['random','nearest_neighbor'],
        'budgets':[200,500,1000],'Cs':CS,'threshold':.5,'seeds':SEEDS,
        'initial_sample':100,'batch_size':10,'global_exploration_fraction':.2,
        'selection':'Max cosine similarity to queried positive anchors; no anchors => uniform batch.',
        'training_label_ablation':'At budget 1000, train matched selected rows with reference labels solely to diagnose oracle label noise.',
        'ideal_proxy':'Use oracle predictions as hypothetical perfect scores; only an audit-cost diagnostic.',
        'scope':'Development experiments; methods retain fixed threshold and original audit. No fresh confirmation or total-compute pricing.'})
    results=[];traces=[];noise=[];ideal=[]
    with threadpool_limits(limits=1):
        for seed in SEEDS:
            known=np.zeros(len(rows),dtype=bool)
            def query(indices):
                assert not known[indices].any()
                known[indices]=True
                return oracle[indices].copy()
            started=time.perf_counter()
            trajectory,trace=nn_trajectory(X,query,seed)
            sampler_seconds=time.perf_counter()-started
            random=np.random.default_rng(seed).permutation(len(rows))
            assert np.array_equal(trajectory[:100],random[:100])
            traces.append({'seed':seed,'sampler_seconds_to_1000':sampler_seconds,'trace':trace,
                           'selected_row_ids':[rows[i]['row_id'] for i in trajectory],
                           'negative_training_classes_at_1000':dict(Counter(labels[rows[i]['row_id']]['source_class'] for i in trajectory if oracle[i]==0)),
                           'queried_training_labels':int(known.sum())})
            for budget in [200,500,1000]:
                train=trajectory[:budget]
                for C in CS:
                    rec,_,_=fit_record(X,oracle,gold,costs,train,seed,budget,C,'nearest_neighbor')
                    rec['sampler_seconds_to_1000']=sampler_seconds
                    results.append(rec)
            # Reference-label ablation changes training labels only; do not use its
            # audit result as an operational method (oracle differs in that ablation).
            for name,train in [('random',random[:1000]),('nearest_neighbor',trajectory[:1000])]:
                for C in [1.,100.]:
                    rec,_,_=fit_record(X,gold,gold,costs,train,seed,1000,C,name+'_reference_label_ablation')
                    rec.pop('audit',None)
                    rec['deployable_policy']=False
                    rec['training_oracle_reference_disagreements']=int((oracle[train]!=gold[train]).sum())
                    noise.append(rec)
            for budget in [200,500,1000]:
                train=random[:budget]
                outcome=audit(oracle.copy(),train,oracle,gold,costs,seed,budget)
                ideal.append({'seed':seed,'budget':budget,**outcome})
            print('NN / label-noise / ideal-audit diagnostics seed',seed,flush=True)
    summary=[]
    for budget in [200,500,1000]:
        for C in CS:
            rs=[r for r in results if r['budget']==budget and r['C']==C]
            trained=[r for r in rs if not r['one_class']]
            summary.append({'budget':budget,'C':C,'training_positive_counts':[r['training_positives'] for r in rs],
                'reference_quality_pass':sum(passes(r['pre_reference_metrics']) for r in trained),
                'oracle_quality_pass':sum(passes(r['pre_oracle_metrics']) for r in trained),
                'audit_pass':sum(r['audit']['audit_pass'] for r in trained),
                'runs_with_positive_api_savings':sum(r['audit']['api_savings_fraction']>1e-10 for r in trained),
                'mean_api_savings_including_oneclass':sum(r['audit']['api_savings_fraction'] for r in trained)/len(rs),
                'mean_api_cost_cny':sum(r['audit']['logical_api_cost_cny'] if not r['one_class'] else float(costs.sum()) for r in rs)/len(rs)})
    s.save(DEST/'nn-results.json',{'records':results,'trajectories':traces,'summary':summary,'new_api_calls':0})
    s.save(DEST/'reference-label-ablation.json',noise)
    s.save(DEST/'ideal-proxy-audit.json',ideal)
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
