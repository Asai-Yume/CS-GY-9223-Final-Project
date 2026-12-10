"""Verify grid inputs, label isolation, all new policy ledgers and unchanged comparisons."""
import csv
from datetime import datetime, timezone
import json
import math
from zoneinfo import ZoneInfo
import numpy as np
import deepseek_smoke as s
from curation_prepare import canonical, title_of
from curation_study import trajectory
from fresh_query_evaluate import STAGES
from fresh_query_scan import ROOT, SEEDS
from proxy_pilot import interval, metrics
from evaluate_scale_query import load_pool
from grid_ab import DEST, CURATION, LEVELS, PARENT, RARE, sha, read_cache, check_frozen
from threadpoolctl import threadpool_limits


def near(a, b):
    assert abs(float(a) - float(b)) < 1e-9, (a, b)


def verify_results(data_dir, directory, cache, methods):
    rows, X, oracle, reference, costs = load_pool(data_dir, cache); n = len(rows)
    full = json.loads((directory / 'full-scan-summary.json').read_text())
    assert full['n'] == n and full['complete']
    near(full['total_known_cached_cost_cny'], costs.sum())
    measured = metrics(oracle, reference)
    for key in ['precision', 'recall', 'f1', 'fpr']: near(full[key], measured[key])
    for key in ['tp', 'fp', 'tn', 'fn']: assert full['confusion_matrix'][key] == measured[key]
    query_scores = None
    if methods == ['query_guided']:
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
                assert len(train) == len(set(train)) == 1000
                assert np.array_equal(train[:100], np.random.default_rng(seed).permutation(n)[:100])
                alternative = 1 - oracle.copy(); alternative[train] = oracle[train]
                replay, _ = trajectory(X, lambda ids: alternative[ids].copy(), seed, method, None, query_scores, None)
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
              'masks_bounds_outputs_costs_and_metrics': 'passed', 'new_api_calls': 0}
    s.save(directory / 'verification-grid.json', result)
    print(json.dumps(result), flush=True)
    return result


def main():
    check_frozen(); cache = read_cache(); settings = json.loads((DEST / 'settings.json').read_text())
    additions = s.jsonl(DEST / 'new-inputs.jsonl'); assert len(additions) == 25
    example = next(t for t in settings if t['new_main'])
    manifest = json.loads((ROOT / example['data_directory'] / 'manifest.json').read_text())
    prior = []
    for name, digest in manifest['new25_exclusions'].items():
        assert sha(ROOT / name) == digest; prior.extend(s.jsonl(ROOT / name))
    assert len(prior) == 90550
    for extract in [lambda r:r['row_id'], lambda r:canonical(r['text']), lambda r:title_of(r['text'])]:
        assert len({extract(r) for r in additions}) == 25
        assert {extract(r) for r in additions}.isdisjoint(extract(r) for r in prior)
    pools = {}; positives = {}; negatives = {}; checked = []; total_fits = 0
    for setting in settings:
        directory = ROOT / setting['data_directory']
        rows, X, oracle, reference, costs = load_pool(directory, cache)
        n = setting['n']; assert reference.sum() == round(n * setting['prevalence'])
        for extract in [lambda r:r['row_id'], lambda r:canonical(r['text']), lambda r:title_of(r['text'])]:
            assert len({extract(r) for r in rows}) == n
        assert all(set(r) == {'row_id', 'text', 'content_hash'} for r in rows)
        pools[setting['key']] = {r['row_id'] for r in rows}
        positives[setting['key']] = {r['row_id'] for r, y in zip(rows, reference) if y}
        negatives[setting['key']] = pools[setting['key']] - positives[setting['key']]
        if setting['new_main']:
            m = json.loads((directory / 'manifest.json').read_text()); base = ROOT / m['base_pool']
            old_rows = s.jsonl(base / 'inputs.jsonl'); old_refs = {r['row_id']:r['reference_label'] for r in s.jsonl(base / 'reference-labels.jsonl')}
            changed = 0
            for before, after, gold in zip(old_rows, rows, reference):
                if before != after:
                    changed += 1; assert old_refs[before['row_id']] == 1 and gold == 0
            assert changed == m['replacement_count']
            checked.append(verify_results(directory, ROOT / setting['main_results_directory'], cache, ['random', 'nearest_neighbor']))
            total_fits += json.loads((directory / 'evaluation-meta.json').read_text())['model_fits']
        qdir = ROOT / setting['query_guided_directory']
        checked.append(verify_results(directory, qdir, cache, ['query_guided']))
        total_fits += json.loads((qdir / 'evaluation-meta.json').read_text())['model_fits']
    for name, _ in LEVELS:
        assert pools[name + '-10k'] < pools[name + '-50k']
    for size in ['10k', '50k']:
        for (higher, _), (lower, _) in zip(LEVELS, LEVELS[1:]):
            assert positives[lower + '-' + size] < positives[higher + '-' + size]
            assert negatives[higher + '-' + size] < negatives[lower + '-' + size]
    for record in cache.values():
        raw = record['response']; usage = raw['usage']
        local = datetime.fromtimestamp(raw['created'], timezone.utc).astimezone(ZoneInfo('Asia/Shanghai'))
        assert local.strftime('%Y-%m-%d') in ['2026-12-08', '2026-12-09']
        peak = local.weekday() < 5 and (9 <= local.hour < 12 or 14 <= local.hour < 18)
        cost = (usage['prompt_cache_hit_tokens'] * .02 + usage['prompt_cache_miss_tokens'] + usage['completion_tokens'] * 4) / 1e6 * (2 if peak else 1)
        near(cost, record['cost_cny'])
    invocations = [json.loads(p.read_text()) for p in DEST.glob('live-invocation-*.json')]
    near(sum(r['ledger_this_invocation']['known_new_cost_cny'] for r in invocations), sum(cache[r['row_id']]['cost_cny'] for r in additions))
    assert sum(r['ledger_this_invocation']['successful_new_responses'] for r in invocations) == 25
    assert sum(r['verified_policy_runs'] for r in checked) == 4620
    result = {'verified_at_utc': s.now(), 'unique_real_responses_verified': len(cache), 'new_real_responses':25,
              'new_policy_runs_verified':4620, 'existing_policy_runs_hash_verified':1680,
              'new_training_trajectories':110, 'new_LR_fits':total_fits, 'new_one_class_failures':110-total_fits,
              'nested_sizes_and_nested_prevalence_subsets':True, 'new_negative_overlap_with90550_previous_records':0,
              'frozen_protocol_source_and_existing_comparisons_unchanged':True,
              'query_guided_same_original_queries_and_sampler':True, 'retuning_on_grid':False,
              'verification_new_API_calls':0, 'results':checked}
    s.save(DEST / 'verification.json', result); print(json.dumps({k:v for k,v in result.items() if k!='results'}), flush=True)


if __name__ == '__main__':
    main()
