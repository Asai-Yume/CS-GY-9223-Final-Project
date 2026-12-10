"""Nineteen fixed budgets on causal sampling prefixes; reuse all existing oracle labels."""
import argparse
import json
import time
from functools import lru_cache

import numpy as np
import deepseek_smoke as s
import budget_grid_evaluate as evaluator
import curation_study
from threadpoolctl import threadpool_limits
from curation_study import trajectory
from evaluate_scale_query import load_pool
from fresh_query_scan import ROOT, SEEDS
from grid_ab import CURATION, sha, read_cache
from budget_ab import DEST as PREVIOUS, METHODS, baseline_training
from budget_ab import check_frozen as check_previous

DEST=ROOT/'artifacts/training-budget-grid-v1'
BUDGETS=[100,200,300,400,500]+list(range(750,3001,250))+list(range(3500,5001,500))
NEW_BUDGETS=[b for b in BUDGETS if b not in [1000,2000]]


def prepare():
    assert not (DEST/'plan.json').exists(), 'Do not overwrite a fixed study.'
    check_previous()
    plan=json.loads((PREVIOUS/'plan.json').read_text())
    plan.update({'created_at_utc':s.now(),'status':'fixed before new dense-budget outcomes; 1000/2000 results known',
        'budgets':BUDGETS,'new_budgets':NEW_BUDGETS,'training_budget':None,
        'new_canonical_trajectories':150,'new_budget_specific_training_attempts':2550,
        'new_policy_runs':107100,'existing_policy_runs_reused':12600,'total_policy_runs':119700,
        'max_training_budget':5000,'audit_rng_salt':1000,
        'sampler_time_kind':'prefix estimate from cumulative single5000 trajectory, includes estimated initial overhead',
        'audit_interval_memoization':'Pure function, same arguments/answers; audit timing not historical speedup evidence.',
        'workers_max':2,'selection_rule':'Lowest mean API cost among tested budgets with all100 primary runs meeting both reference targets; descriptive development selection only.',
        'no_new_data':True,'no_new_prevalence_levels':True})
    s.save(DEST/'plan.json',plan)
    settings=json.loads((PREVIOUS/'settings.json').read_text())
    for setting in settings:
        setting['dense_directory']=str((DEST/'results'/setting['key']).relative_to(ROOT))
        for budget in NEW_BUDGETS:
            s.save(ROOT/setting['dense_directory']/f'budget-{budget:04d}'/'plan.json',
                   {**plan,'training_budget':budget,'setting':setting})
    s.save(DEST/'settings.json',settings)
    print('Prepared19 budgets x10 settings x3 methods;17 new budgets; API calls=0.',flush=True)


def freeze():
    assert not (DEST/'frozen-before-evaluation.json').exists()
    check_previous()
    hashes=dict(json.loads((PREVIOUS/'frozen-before-evaluation.json').read_text())['files'])
    paths=[ROOT/'budget_grid.py',ROOT/'budget_grid_evaluate.py',ROOT/'budget_ab.py',ROOT/'budget_ab_evaluate.py',
           ROOT.parent/'training-budget-grid-plan.md',PREVIOUS/'frozen-before-evaluation.json',PREVIOUS/'verification.json']
    for setting in json.loads((DEST/'settings.json').read_text()):
        paths.extend(p for p in (ROOT/setting['budget2000_directory']).rglob('*') if p.is_file())
    paths.extend(p for p in DEST.rglob('*') if p.is_file())
    hashes.update({str(p.relative_to(ROOT.parent)):sha(p) for p in paths})
    s.save(DEST/'frozen-before-evaluation.json',{'created_at_utc':s.now(),
        'budgets1000_and2000_outcomes_known':True,'new_budget_results_not_evaluated_yet':True,'files':hashes})
    print('Frozen dense grid, evaluator, all old inputs/cache/results and new plans.',flush=True)


def check_frozen():
    for name,digest in json.loads((DEST/'frozen-before-evaluation.json').read_text())['files'].items():
        assert sha(ROOT.parent/name)==digest,name


def old2000_training(setting):
    with np.load(ROOT/setting['budget2000_directory']/'model-scores-and-training.npz') as arrays:
        return {(m,seed):arrays[f'{m}_{seed}_train'].copy() for m in METHODS for seed in SEEDS}


def canonical(setting,data,query_scores):
    directory=DEST/'trajectories'/setting['key']; path=directory/'complete.json'
    if path.exists():
        with np.load(directory/'selected-and-prefix-times.npz') as stored:
            arrays={k:stored[k] for k in stored.files}
        return arrays,json.loads((directory/'traces.json').read_text())
    old1000=baseline_training(setting); old2000=old2000_training(setting)
    rows,X,oracle,_,_=data; arrays={}; traces=[]
    with threadpool_limits(limits=1):
        for method in METHODS:
            for seed in SEEDS:
                observed=[]; revealed=np.zeros(len(X),dtype=bool)
                def query(ids):
                    assert not revealed[ids].any()
                    revealed[ids]=True
                    observed.extend(int(i) for i in ids)
                    return oracle[ids].copy()
                started=time.perf_counter()
                train,trace=trajectory(X,query,seed,method,None,query_scores,None,budget=5000)
                wall=time.perf_counter()-started
                assert len(train)==len(set(observed))==5000 and np.array_equal(train,observed)
                assert np.array_equal(train[:1000],old1000[method,seed])
                assert np.array_equal(train[:2000],old2000[method,seed])
                overhead=max(0.,wall-trace[-1]['selection_seconds'])
                times=np.array([overhead+next(t['selection_seconds'] for t in trace if t['budget']==b) for b in BUDGETS])
                prefix=f'{method}_{seed}'
                arrays[prefix+'_train']=train; arrays[prefix+'_seconds']=times
                traces.append({'method':method,'seed':seed,'trace':trace,'max_budget_sampler_seconds':wall,
                               'estimated_initial_overhead_seconds':overhead,
                               'training_row_ids':[rows[i]['row_id'] for i in train]})
    directory.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(directory/'selected-and-prefix-times.npz',**arrays)
    s.save(directory/'traces.json',traces)
    s.save(path,{'created_at_utc':s.now(),'trajectories':15,'max_budget':5000,'old_prefix_matches':30,
                 'input_row_ids_sha256':s.digest([r['row_id'] for r in rows])})
    print(json.dumps({'event':'canonical_sampling_complete','setting':setting['key'],'trajectories':15}),flush=True)
    return arrays,traces


def evaluate(shard):
    check_frozen(); cache=read_cache()
    # Memoize a pure function without changing any bound or stopping rule.
    curation_study.interval=lru_cache(maxsize=100000)(curation_study.interval)
    settings=sorted(json.loads((DEST/'settings.json').read_text()),key=lambda r:(-r['n'],-r['prevalence']))[shard::2]
    Q=np.load(CURATION/'query-embeddings.npy')
    for setting in settings:
        data=load_pool(ROOT/setting['data_directory'],cache)
        started=time.perf_counter()
        with threadpool_limits(limits=1): similarities=data[1]@Q.T
        query_scores=np.c_[similarities[:,:4].max(axis=1),similarities[:,4:].max(axis=1)]
        preprocess={'query_scoring_seconds':time.perf_counter()-started,'query_embeddings_reused':True,
            'query_design_work_unpriced':True,'charged_once_per_query_not_per_budget_or_audit_draw':True}
        directory=ROOT/setting['dense_directory']
        if not (directory/'query-preprocessing.json').exists():s.save(directory/'query-preprocessing.json',preprocess)
        arrays,traces=canonical(setting,data,query_scores)
        trace_map={(t['method'],t['seed']):t['trace'] for t in traces}
        def prefix_trajectory(X,query,seed,method,clusters,unused_scores,curated,budget):
            train=arrays[f'{method}_{seed}_train'][:budget].copy()
            query(train[:100])
            for start in range(100,budget,10): query(train[start:start+10])
            return train,[t for t in trace_map[method,seed] if t['budget']<=budget]
        evaluator.load=lambda data=data:data; evaluator.trajectory=prefix_trajectory
        for budget in NEW_BUDGETS:
            out=directory/f'budget-{budget:04d}'
            if (out/'evaluation-meta.json').exists(): continue
            evaluator.OUT=out; evaluator.TRAINING_BUDGET=budget
            evaluator.SAMPLER_SECONDS={(m,seed):float(arrays[f'{m}_{seed}_seconds'][BUDGETS.index(budget)]) for m in METHODS for seed in SEEDS}
            s.save(out/'full-scan-summary.json',json.loads((ROOT/setting['budget2000_directory']/'full-scan-summary.json').read_text()))
            evaluator.main()
            metadata=json.loads((out/'evaluation-meta.json').read_text())
            print(json.dumps({'event':'budget_complete','shard':shard,'setting':setting['key'],'budget':budget,
                              'model_fits':metadata['model_fits'],'policy_runs':metadata['policy_runs']}),flush=True)
        s.save(directory/'complete.json',{'created_at_utc':s.now(),'new_budgets':NEW_BUDGETS,'new_policy_runs':10710,'new_api_calls':0})
    print(json.dumps({'event':'shard_complete','shard':shard,'settings':len(settings),'new_api_calls':0}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['prepare','freeze','evaluate'])
    parser.add_argument('--shard',type=int,choices=[0,1])
    args=parser.parse_args()
    if args.command=='evaluate':
        assert args.shard is not None; evaluate(args.shard)
    else:globals()[args.command]()
