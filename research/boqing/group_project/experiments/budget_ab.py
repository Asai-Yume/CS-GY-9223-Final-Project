"""Fixed budget1000 vs2000 A/B on existing pools and real-response cache."""
import argparse
import difflib
import json
import time

import numpy as np

import deepseek_smoke as s
import budget_ab_evaluate as evaluator
from threadpoolctl import threadpool_limits
from curation_study import trajectory
from evaluate_scale_query import load_pool
from fresh_query_scan import ROOT, SEEDS
from grid_ab import DEST as GRID, CURATION, QUERIES, sha, read_cache, full_summary
from grid_ab import check_frozen as check_grid_frozen

DEST = ROOT / 'artifacts/training-budget-ab-v1'
METHODS = ['random', 'nearest_neighbor', 'query_guided']
BUDGET = 2000


def prepare():
    assert not (DEST / 'plan.json').exists(), 'Existing frozen study must not be resampled.'
    check_grid_frozen()
    settings = json.loads((GRID / 'settings.json').read_text())
    plan = {'created_at_utc':s.now(), 'status':'fixed before budget2000 outcomes; budget1000 outcomes known',
            'budgets':[1000,2000], 'training_budget':2000, 'audit_rng_salt':1000,
            'methods':METHODS, 'seeds':SEEDS, 'initial':100, 'batch_size':10,
            'global_random_exploration':.2, 'LR_C':10, 'class_weight':'balanced',
            'candidate':{'threshold':.03}, 'direct_proxy_threshold':.5,
            'quality_targets':{'reference_precision':.9,'reference_recall':.9},
            'audit_fractions':[.05,.2,.5,.8,1.], 'audit_replicates':[-1]+list(range(20)),
            'primary':'Same5 training seeds x20 audit draws; original-five separately retained.',
            'new_trajectories':150, 'new_policy_runs':6300, 'existing_policy_runs_reused':6300,
            'training_prefix_must_equal_existing1000':True,
            'query_guided_queries':QUERIES, 'query_embedding_sha256':sha(CURATION/'query-embeddings.npy'),
            'expected_new_api_calls':0, 'expected_new_api_spending_cny':0,
            'cost_scope':'Unique training+routing+audit+fallback row usage. Local phase timings separate; no hardware bill or new cold embedding measurement.',
            'interpretation':'Dependent controlled budget A/B; same-gate policy, no retuning, no new independent data.',
            'no_curated_examples':True, 'no_new_oracle_configuration':True}
    s.save(DEST/'plan.json',plan)
    for setting in settings:
        setting['budget2000_directory'] = str((DEST/'results'/setting['key']).relative_to(ROOT))
        s.save(ROOT/setting['budget2000_directory']/'plan.json',{**plan,'setting':setting})
    s.save(DEST/'settings.json',settings)
    source=(ROOT/'fresh_query_evaluate.py').read_text().splitlines(keepends=True)
    derived=(ROOT/'budget_ab_evaluate.py').read_text().splitlines(keepends=True)
    (DEST/'evaluator-changes.diff').write_text(''.join(difflib.unified_diff(source,derived,fromfile='fresh_query_evaluate.py',tofile='budget_ab_evaluate.py')))
    print('Prepared10 fixed settings; no inputs, embeddings or API calls added.',flush=True)


def freeze():
    assert not (DEST/'frozen-before-evaluation.json').exists(), 'Do not re-freeze after evaluation.'
    paths=[ROOT/name for name in ['budget_ab.py','budget_ab_evaluate.py','fresh_query_evaluate.py',
            'curation_study.py','proxy_pilot.py','deepseek_smoke.py','fresh_query_scan.py',
            'evaluate_scale_query.py','grid_ab.py']]
    paths += [ROOT.parent/'training-budget-ab-plan.md',CURATION/'query-embeddings.npy',CURATION/'plan.json',
              GRID/'cache-index.jsonl',GRID/'frozen-before-evaluation.json',GRID/'verification.json',
              GRID/'grid-summary.csv',GRID/'grid-runs.csv']
    for setting in json.loads((DEST/'settings.json').read_text()):
        for key in ['main_results_directory','query_guided_directory']:
            paths += [p for p in (ROOT/setting[key]).rglob('*') if p.is_file()]
    for entry in s.jsonl(GRID/'cache-index.jsonl'):
        paths.append(ROOT/entry['cache_path'])
    paths += [p for p in DEST.rglob('*') if p.is_file()]
    hashes={str(p.relative_to(ROOT.parent)):sha(p) for p in sorted(set(paths))}
    s.save(DEST/'frozen-before-evaluation.json',{
        'created_at_utc':s.now(), 'budget1000_results_known':True,
        'budget2000_results_not_evaluated_yet':True, 'files':hashes})
    print('Frozen protocol, evaluator, all pools, real responses and budget1000 comparisons.',flush=True)


def check_frozen():
    for name,digest in json.loads((DEST/'frozen-before-evaluation.json').read_text())['files'].items():
        assert sha(ROOT.parent/name)==digest,name


def baseline_training(setting):
    result={}
    for key,methods in [('main_results_directory',METHODS[:2]),('query_guided_directory',METHODS[2:])]:
        with np.load(ROOT/setting[key]/'model-scores-and-training.npz') as data:
            result.update({(method,seed):data[f'{method}_{seed}_train'].copy() for method in methods for seed in SEEDS})
    return result


def evaluate():
    check_frozen(); cache=read_cache()
    Q=np.load(CURATION/'query-embeddings.npy'); assert Q.shape==(8,384)
    assert json.loads((CURATION/'plan.json').read_text())['query_texts']==QUERIES
    previous_out,previous_load,previous_trajectory=evaluator.OUT,evaluator.load,evaluator.trajectory
    try:
        for setting in json.loads((DEST/'settings.json').read_text()):
            result_dir=ROOT/setting['budget2000_directory']
            if (result_dir/'evaluation-meta.json').exists():
                print('Reused completed',setting['key'],flush=True); continue
            data_dir=ROOT/setting['data_directory']; data=load_pool(data_dir,cache)
            old_training=baseline_training(setting)
            started=time.perf_counter()
            with threadpool_limits(limits=1):
                similarities=data[1]@Q.T
            query_scores=np.c_[similarities[:,:4].max(axis=1),similarities[:,4:].max(axis=1)]
            s.save(result_dir/'query-preprocessing.json',{
                'query_scoring_seconds':time.perf_counter()-started,'query_embeddings_reused':True,
                'query_embedding_source':str(CURATION.relative_to(ROOT)),
                'query_design_work_unpriced':True,'charged_once_per_query_not_per_audit_draw':True})
            def continued(X,query,seed,method,clusters,unused_scores,curated,budget=2000):
                assert budget==BUDGET
                selected,trace=trajectory(X,query,seed,method,clusters,
                    query_scores if method=='query_guided' else None,curated,budget)
                assert np.array_equal(selected[:1000],old_training[method,seed]),(method,seed)
                return selected,trace
            full_summary(data_dir,result_dir,cache)
            evaluator.OUT=result_dir; evaluator.load=lambda data=data:data
            evaluator.trajectory=continued; evaluator.main()
            print('Completed budget2000',setting['key'],flush=True)
    finally:
        evaluator.OUT,evaluator.load,evaluator.trajectory=previous_out,previous_load,previous_trajectory
    print('Completed6300 new replays; budget1000 comparisons unchanged; new API calls=0.',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['prepare','freeze','evaluate'])
    globals()[parser.parse_args().command]()
