"""Verify all dense-grid ledgers, causal prefixes and unchanged baselines."""
import argparse
import csv
import json
import math
from functools import lru_cache
import numpy as np
import deepseek_smoke as s
from curation_study import trajectory
from fresh_query_evaluate import STAGES
from fresh_query_scan import ROOT,SEEDS
from proxy_pilot import interval,metrics
from evaluate_scale_query import load_pool
from grid_ab import CURATION,read_cache
from budget_ab import baseline_training
from budget_grid import DEST,METHODS,BUDGETS,NEW_BUDGETS,check_frozen,old2000_training
from threadpoolctl import threadpool_limits
interval=lru_cache(maxsize=100000)(interval)


def near(a, b):
    assert abs(float(a) - float(b)) < 1e-9, (a, b)


def verify_results(data_dir, directory, data, methods, setting, canonical_arrays, budget):
    rows, X, oracle, reference, costs = data; n = len(rows)
    full = json.loads((directory / 'full-scan-summary.json').read_text())
    assert full['n'] == n and full['complete']
    near(full['total_known_cached_cost_cny'], costs.sum())
    measured = metrics(oracle, reference)
    for key in ['precision', 'recall', 'f1', 'fpr']: near(full[key], measured[key])
    for key in ['tp', 'fp', 'tn', 'fn']: assert full['confusion_matrix'][key] == measured[key]
    with (directory / 'policy-runs.csv').open(encoding='utf-8-sig') as f:
        records = list(csv.DictReader(f))
    with np.load(directory / 'model-scores-and-training.npz') as stored:
        arrays = {name: stored[name] for name in stored.files}
    with np.load(directory / 'policy-masks.npz') as stored:
        masks = {name: stored[name] for name in stored.files}
    looks_by_run = {r['run_id']: r['looks'] for r in s.jsonl(directory / 'audit-looks.jsonl')}
    traces = json.loads((directory / 'trajectories.json').read_text())
    assert len(records) == len(looks_by_run) == 210 * len(methods) and len(traces) == 5 * len(methods)

    for method in methods:
        for seed in SEEDS:
            prefix=f'{method}_{seed}'
            train=arrays[prefix+'_train']
            assert len(train)==len(set(train))==budget
            assert np.array_equal(train,canonical_arrays[prefix+'_train'][:budget])
            trace=next(t for t in traces if t['method']==method and t['seed']==seed)
            assert trace['training_row_ids']==[rows[i]['row_id'] for i in train]
            assert trace['trace'][-1]['budget']==budget
            assert trace['trace'][-1]['positives']==int(oracle[train].sum())
    common_initial={}; pre_cache={}

    for r in records:
        run = int(r['run_id']); seed = int(r['model_seed'])
        prefix = f"{r['method']}_{seed}"
        train = arrays[prefix + '_train']
        one_class = r['one_class'] == 'True'
        assert one_class == (np.unique(oracle[train]).size < 2)
        assert int(r['training_positives']) == int(oracle[train].sum())
        near(r['sampler_seconds'], canonical_arrays[prefix+'_seconds'][BUDGETS.index(budget)])
        score = None if one_class else arrays[prefix + '_score']
        ms = {name: np.unpackbits(masks[name][run])[:n].astype(bool) for name in STAGES + ['known', 'output']}
        trained = np.zeros(n, bool); trained[train] = True
        assert np.array_equal(ms['training'], trained)
        routed = (~trained) & (score >= .03) if not one_class and r['execution'] == 'score_routing' else np.zeros(n, bool)
        assert np.array_equal(ms['routing'], routed)
        initial = trained | routed
        pred = (score >= .5).astype(int) if not one_class and r['execution'] == 'direct_proxy' else np.zeros(n, int)
        pred[initial] = oracle[initial]
        if not one_class:
            for name, labels in [('reference',reference),('oracle',oracle)]:
                key=(prefix,r['execution'],name)
                if key not in pre_cache: pre_cache[key]=metrics(pred,labels)
                for metric,value in pre_cache[key].items(): near(r['pre_'+name+'_'+metric],value)
        near(r['threshold'], .03 if r['execution'] == 'score_routing' else .5)
        replicate = int(r['audit_replicate'])
        expected_seed = seed if replicate == -1 else 900000 + seed * 100 + replicate
        assert int(r['audit_seed']) == expected_seed
        expected_audit = np.zeros(n, bool)
        looks = looks_by_run[run]
        if not one_class:
            orders = [np.random.default_rng(np.random.SeedSequence([expected_seed, 1000, stratum])).permutation(
                np.flatnonzero((~initial) & (pred == value))) for stratum, value in [(0, 1), (1, 0)]]
            assert [look['fraction'] for look in looks] == [.05, .2, .5, .8, 1.][:len(looks)]
            K = int(oracle[initial].sum())
            for index, look in enumerate(looks):
                p, m = [ids[:math.ceil(len(ids) * look['fraction'])] for ids in orders]
                low, _ = interval(len(orders[0]), len(p), int(oracle[p].sum()))
                _, high = interval(len(orders[1]), len(m), int(oracle[m].sum()))
                plb = (K + low) / (K + len(orders[0])) if K + len(orders[0]) else 0
                rlb = (K + low) / (K + low + high) if K + low + high else 0
                near(look['precision_lower'], plb); near(look['recall_lower'], rlb)
                assert look['unique_labels'] == initial.sum() + len(p) + len(m)
                passed = plb >= .9 and rlb >= .9
                assert not passed or index == len(looks) - 1
            assert (r['audit_pass'] == 'True') == passed
            near(r['stop_fraction'], looks[-1]['fraction'])
            expected_audit[p] = True; expected_audit[m] = True
        else:
            assert not looks and r['audit_pass'] == 'False'
        assert np.array_equal(ms['audit'], expected_audit)
        fallback_flag = r['fallback'] == 'True'
        assert fallback_flag == (r['audit_pass'] == 'False')
        expected_fallback = (~initial) & (~expected_audit) if fallback_flag else np.zeros(n, bool)
        assert np.array_equal(ms['fallback'], expected_fallback)
        assert np.all(sum(ms[name].astype(int) for name in STAGES) <= 1)
        assert np.array_equal(ms['known'], initial | expected_audit | expected_fallback)
        assert np.array_equal(ms['output'][ms['known']], oracle[ms['known']])
        assert np.array_equal(ms['output'][~ms['known']], pred[~ms['known']])
        for name in STAGES:
            assert ms[name].sum() == int(r[name + '_labels'])
            near(costs[ms[name]].sum(), r[name + '_cost_cny'])
        assert ms['known'].sum() == int(r['unique_oracle_labels'])
        assert (~ms['known']).sum() == int(r['proxy_decisions_retained'])
        near(costs[ms['known']].sum(), r['api_cost_cny'])
        near(1 - costs[ms['known']].sum() / costs.sum(), r['api_savings_fraction'])
        assert int(r['new_api_calls']) == 0
        if budget==100:
            key=(seed,r['execution'],r['audit_group'],replicate)
            signature=(r['api_cost_cny'],masks['known'][run].tobytes(),masks['output'][run].tobytes())
            if r['method']=='random': common_initial[key]=signature
            else: assert common_initial[key]==signature
        for name, labels in [('reference', reference), ('oracle', oracle)]:
            measured = metrics(ms['output'].astype(int), labels)
            for key, value in measured.items():
                near(value, r['final_' + name + '_' + key])
            passed = measured['precision'] >= .9 and measured['recall'] >= .9
            assert (r[name + '_quality_pass'] == 'True') == passed

    summary = json.loads((directory / 'policy-summary.json').read_text())
    assert len(summary) == 4 * len(methods)
    for item in summary:
        rs = [r for r in records if all(r[k] == item[k] for k in ['audit_group', 'method', 'execution'])]
        assert len(rs) == item['runs'] == (100 if item['audit_group'] == 'primary_repeated' else 5)
        for name, value in item.items():
            if name.startswith('mean_'):
                near(value, np.mean([float(r[name[5:]]) for r in rs]))
        for name in ['audit_pass', 'fallback', 'reference_quality_pass', 'oracle_quality_pass', 'one_class']:
            assert item[name + '_count'] == sum(r[name] == 'True' for r in rs)
        assert item['census_count'] == sum(int(r['unique_oracle_labels']) == n for r in rs)
        for fraction in [.05, .2, .5, .8, 1.]:
            assert item[f'stops_at_{fraction:g}'] == sum(bool(r['stop_fraction']) and float(r['stop_fraction']) == fraction for r in rs)

    result = {'result_directory': str(directory.relative_to(ROOT)), 'data_directory': str(data_dir.relative_to(ROOT)),
              'n': n, 'methods': methods, 'verified_policy_runs': len(records),
              'training_budget': budget, 'canonical_prefix_checks': 5 * len(methods),
              'common_initial100_comparisons': 420 if budget==100 else 0,
              'masks_bounds_outputs_costs_and_metrics': 'passed', 'new_api_calls': 0}
    s.save(directory / 'verification-grid.json', result)
    print(json.dumps(result), flush=True)
    return result


def verify_canonical(setting,data):
    directory=DEST/'trajectories'/setting['key']
    with np.load(directory/'selected-and-prefix-times.npz') as stored: arrays={k:stored[k] for k in stored.files}
    traces=json.loads((directory/'traces.json').read_text())
    rows,X,oracle,reference,costs=data
    with threadpool_limits(limits=1): similarities=X@np.load(CURATION/'query-embeddings.npy').T
    query_scores=np.c_[similarities[:,:4].max(axis=1),similarities[:,4:].max(axis=1)]
    old1000=baseline_training(setting);old2000=old2000_training(setting)
    with threadpool_limits(limits=1):
        for method in METHODS:
            for seed in SEEDS:
                prefix=f'{method}_{seed}';train=arrays[prefix+'_train']
                assert len(train)==len(set(train))==5000
                assert np.array_equal(train[:100],np.random.default_rng(seed).permutation(len(X))[:100])
                assert np.array_equal(train[:1000],old1000[method,seed])
                assert np.array_equal(train[:2000],old2000[method,seed])
                alternative=1-oracle.copy();alternative[train]=oracle[train];observed=[]
                def query(ids):
                    assert len(ids)==(100 if not observed else 10)
                    observed.extend(int(i) for i in ids)
                    return alternative[ids].copy()
                replay,_=trajectory(X,query,seed,method,None,query_scores,None,budget=5000)
                assert np.array_equal(train,replay) and np.array_equal(train,observed)
                trace=next(t for t in traces if t['method']==method and t['seed']==seed)
                assert trace['training_row_ids']==[rows[i]['row_id'] for i in train]
                assert [t['budget'] for t in trace['trace']]==list(range(100,5001,10))
                for i,budget in enumerate(BUDGETS):
                    t=next(t for t in trace['trace'] if t['budget']==budget)
                    assert t['positives']==int(oracle[train[:budget]].sum())
                    near(arrays[prefix+'_seconds'][i],trace['estimated_initial_overhead_seconds']+t['selection_seconds'])
                assert (np.diff(arrays[prefix+'_seconds'])>=0).all()
    return arrays


def verify(shard):
    check_frozen();cache=read_cache();checked=[];fits=0
    settings=sorted(json.loads((DEST/'settings.json').read_text()),key=lambda r:(-r['n'],-r['prevalence']))[shard::2]
    for setting in settings:
        data_dir=ROOT/setting['data_directory'];data=load_pool(data_dir,cache)
        canonical_arrays=verify_canonical(setting,data)
        for budget in NEW_BUDGETS:
            directory=ROOT/setting['dense_directory']/f'budget-{budget:04d}'
            checked.append(verify_results(data_dir,directory,data,METHODS,setting,canonical_arrays,budget))
            meta=json.loads((directory/'evaluation-meta.json').read_text())
            assert meta['training_budget']==budget and meta['audit_rng_salt']==1000 and meta['new_api_calls']==0
            fits+=meta['model_fits']
    result={'verified_at_utc':s.now(),'shard':shard,'settings':len(settings),
        'new_policy_runs_verified':sum(r['verified_policy_runs'] for r in checked),
        'new_model_prefix_checks':sum(r['canonical_prefix_checks'] for r in checked),
        'old1000_and2000_prefix_checks':len(settings)*30,
        'max_trajectory_unqueried_label_perturbation_checks':len(settings)*15,
        'common_initial100_policy_comparisons':sum(r['common_initial100_comparisons'] for r in checked),
        'new_LR_fits':fits,'new_one_class_failures':len(settings)*255-fits,'new_API_calls':0,'results':checked}
    s.save(DEST/f'verification-shard{shard}.json',result)
    print(json.dumps({k:v for k,v in result.items() if k!='results'}),flush=True)


def combine():
    results=[json.loads((DEST/f'verification-shard{i}.json').read_text()) for i in [0,1]]
    sums={k:sum(r[k] for r in results) for k in ['new_policy_runs_verified','new_model_prefix_checks',
        'old1000_and2000_prefix_checks','max_trajectory_unqueried_label_perturbation_checks',
        'common_initial100_policy_comparisons','new_LR_fits','new_one_class_failures','new_API_calls']}
    assert sums['new_policy_runs_verified']==107100 and sums['new_model_prefix_checks']==2550
    assert sums['old1000_and2000_prefix_checks']==300 and sums['max_trajectory_unqueried_label_perturbation_checks']==150
    assert sums['new_LR_fits']+sums['new_one_class_failures']==2550
    s.save(DEST/'verification.json',{'verified_at_utc':s.now(),**sums,
        'existing_policy_runs_hash_verified':12600,'total_policy_runs':119700,
        'all_frozen_source_inputs_cache_old_results_unchanged':True,'new_dataset_records':0,
        'new_API_spending_cny':0,'same_audit_rng_salt':1000,'threshold_retuned':False,'shard_results':results})
    print(json.dumps(sums),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--shard',type=int,choices=[0,1]);parser.add_argument('--combine',action='store_true')
    args=parser.parse_args()
    if args.combine:combine()
    else:
        assert args.shard is not None;verify(args.shard)
