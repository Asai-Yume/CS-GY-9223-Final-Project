"""Independent row-ledger, audit and paired-prefix verification for budget2000."""
import csv
import json
import math
import numpy as np
import deepseek_smoke as s
from curation_study import trajectory
from fresh_query_evaluate import STAGES
from fresh_query_scan import ROOT, SEEDS
from proxy_pilot import interval, metrics
from evaluate_scale_query import load_pool
from grid_ab import CURATION, read_cache
from budget_ab import DEST, METHODS, check_frozen, baseline_training
from threadpoolctl import threadpool_limits


def near(a, b):
    assert abs(float(a) - float(b)) < 1e-9, (a, b)


def verify_results(data_dir, directory, cache, methods, setting):
    rows, X, oracle, reference, costs = load_pool(data_dir, cache); n = len(rows)
    old_training = baseline_training(setting)
    full = json.loads((directory / 'full-scan-summary.json').read_text())
    assert full['n'] == n and full['complete']
    near(full['total_known_cached_cost_cny'], costs.sum())
    measured = metrics(oracle, reference)
    for key in ['precision', 'recall', 'f1', 'fpr']: near(full[key], measured[key])
    for key in ['tp', 'fp', 'tn', 'fn']: assert full['confusion_matrix'][key] == measured[key]
    query_scores = None
    if 'query_guided' in methods:
        with threadpool_limits(limits=1):
            similarities = X @ np.load(CURATION / 'query-embeddings.npy').T
        query_scores = np.c_[similarities[:, :4].max(axis=1), similarities[:, 4:].max(axis=1)]
    with (directory / 'policy-runs.csv').open(encoding='utf-8-sig') as f:
        records = list(csv.DictReader(f))
    with np.load(directory / 'model-scores-and-training.npz') as stored:
        arrays = {name: stored[name] for name in stored.files}
    with np.load(directory / 'policy-masks.npz') as stored:
        masks = {name: stored[name] for name in stored.files}
    looks_by_run = {r['run_id']: r['looks'] for r in s.jsonl(directory / 'audit-looks.jsonl')}
    traces = json.loads((directory / 'trajectories.json').read_text())
    assert len(records) == len(looks_by_run) == 210 * len(methods) and len(traces) == 5 * len(methods)

    # Flip every unrequested label: neither sampler may access these answers.
    with threadpool_limits(limits=1):
        for method in methods:
            for seed in SEEDS:
                train = arrays[f'{method}_{seed}_train']
                assert len(train) == len(set(train)) == 2000
                assert np.array_equal(train[:1000], old_training[method, seed])
                assert np.array_equal(train[:100], np.random.default_rng(seed).permutation(n)[:100])
                alternative = 1 - oracle.copy(); alternative[train] = oracle[train]
                replay, _ = trajectory(X, lambda ids: alternative[ids].copy(), seed, method, None, query_scores, None, budget=2000)
                assert np.array_equal(replay, train), (method, seed)
                trace = next(t for t in traces if t['method'] == method and t['seed'] == seed)
                assert trace['training_row_ids'] == [rows[i]['row_id'] for i in train]

    for r in records:
        run = int(r['run_id']); seed = int(r['model_seed'])
        prefix = f"{r['method']}_{seed}"
        train = arrays[prefix + '_train']
        one_class = r['one_class'] == 'True'
        assert one_class == (np.unique(oracle[train]).size < 2)
        score = None if one_class else arrays[prefix + '_score']
        ms = {name: np.unpackbits(masks[name][run])[:n].astype(bool) for name in STAGES + ['known', 'output']}
        trained = np.zeros(n, bool); trained[train] = True
        assert np.array_equal(ms['training'], trained)
        routed = (~trained) & (score >= .03) if not one_class and r['execution'] == 'score_routing' else np.zeros(n, bool)
        assert np.array_equal(ms['routing'], routed)
        initial = trained | routed
        pred = (score >= .5).astype(int) if not one_class and r['execution'] == 'direct_proxy' else np.zeros(n, int)
        pred[initial] = oracle[initial]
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
              'unqueried_label_perturbation_checks': 5 * len(methods),
              'training_budget': 2000, 'original1000_prefix_checks': 5 * len(methods),
              'masks_bounds_outputs_costs_and_metrics': 'passed', 'new_api_calls': 0}
    s.save(directory / 'verification-budget.json', result)
    print(json.dumps(result), flush=True)
    return result


def main():
    check_frozen(); cache=read_cache()
    settings=json.loads((DEST/'settings.json').read_text()); checked=[]; fits=0
    for setting in settings:
        directory=ROOT/setting['budget2000_directory']
        checked.append(verify_results(ROOT/setting['data_directory'],directory,cache,METHODS,setting))
        metadata=json.loads((directory/'evaluation-meta.json').read_text())
        assert metadata['training_budget']==2000 and metadata['audit_rng_salt']==1000
        assert metadata['new_api_calls']==0
        fits+=metadata['model_fits']
    assert sum(r['verified_policy_runs'] for r in checked)==6300
    assert sum(r['original1000_prefix_checks'] for r in checked)==150
    result={'verified_at_utc':s.now(),'new_policy_runs_verified':6300,
            'existing_budget1000_policy_runs_hash_verified':6300,
            'unique_cached_real_responses_verified':len(cache),
            'new_training_trajectories':150,'new_LR_fits':fits,'new_one_class_failures':150-fits,
            'training_prefix_checks':150,'unqueried_label_perturbation_checks':150,
            'all_frozen_source_data_cache_and_old_comparisons_unchanged':True,
            'audit_rng_salt_unchanged':1000,'threshold_retuned':False,
            'new_api_calls':0,'new_api_spending_cny':0,'new_dataset_records':0,
            'results':checked}
    s.save(DEST/'verification.json',result)
    print(json.dumps({k:v for k,v in result.items() if k!='results'}),flush=True)


if __name__=='__main__':
    main()
