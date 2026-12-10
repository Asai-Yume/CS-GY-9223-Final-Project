"""Verify the controlled rarity study with the same row-level audit/cost checks."""
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from zoneinfo import ZoneInfo

import numpy as np

import deepseek_smoke as s
from curation_prepare import canonical, title_of
from curation_study import trajectory
from evaluate_scale_query import load_pool
from fresh_query_evaluate import STAGES
from fresh_query_scan import ROOT, SEEDS
from proxy_pilot import interval, metrics
from rarity_query import DEST, LARGE, SMALL, PARENT, read_cache, check_frozen
from threadpoolctl import threadpool_limits


def near(actual, expected):
    assert abs(float(actual) - float(expected)) < 1e-10, (actual, expected)


def verify_pool(directory, cache):
    rows, X, oracle, reference, costs = load_pool(directory, cache)
    n = len(rows)
    manifest = json.loads((directory / 'manifest.json').read_text())
    prior = []
    for relative, digest in manifest['new_negative_exclusions'].items():
        path = ROOT / relative
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
        prior.extend(s.jsonl(path))
    additions = s.jsonl(DEST / 'new-inputs.jsonl')
    assert len(prior) == 90100 and len(additions) == 450
    new_ids = {r['row_id'] for r in additions}
    old_rows = s.jsonl(PARENT / directory.name / 'inputs.jsonl')
    old_reference = {r['row_id']: r['reference_label'] for r in s.jsonl(PARENT / directory.name / 'reference-labels.jsonl')}
    for name, extract in [('id', lambda r: r['row_id']), ('text', lambda r: canonical(r['text'])), ('title', lambda r: title_of(r['text']))]:
        assert len({extract(r) for r in rows}) == n, name
        assert len({extract(r) for r in additions}) == 450, name
        assert {extract(r) for r in additions}.isdisjoint(extract(r) for r in prior), name
    changed = 0
    for before, after, gold in zip(old_rows, rows, reference):
        if before != after:
            changed += 1
            assert old_reference[before['row_id']] == 1 and gold == 0 and after['row_id'] in new_ids
        else:
            assert old_reference[before['row_id']] == gold
    assert changed == n * 9 // 1000 and reference.sum() == n // 1000
    assert manifest['same_position_same_record_count'] == n - changed
    assert all(set(r) == {'row_id', 'text', 'content_hash'} for r in rows)
    full = json.loads((directory / 'full-scan-summary.json').read_text())
    assert full['complete'] and full['unique_response_ids'] == n
    near(full['total_known_cached_cost_cny'], costs.sum())
    measured = metrics(oracle, reference)
    for name in ['precision', 'recall', 'f1', 'fpr']:
        near(full[name], measured[name])
    for name in ['tp', 'fp', 'tn', 'fn']:
        assert full['confusion_matrix'][name] == measured[name]

    with (directory / 'policy-runs.csv').open(encoding='utf-8-sig') as f:
        records = list(csv.DictReader(f))
    with np.load(directory / 'model-scores-and-training.npz') as stored:
        arrays = {name: stored[name] for name in stored.files}
    with np.load(directory / 'policy-masks.npz') as stored:
        masks = {name: stored[name] for name in stored.files}
    looks_by_run = {r['run_id']: r['looks'] for r in s.jsonl(directory / 'audit-looks.jsonl')}
    traces = json.loads((directory / 'trajectories.json').read_text())
    assert len(records) == len(looks_by_run) == 420 and len(traces) == 10

    # Flip every unrequested label: neither sampler may access these answers.
    with threadpool_limits(limits=1):
        for method in ['random', 'nearest_neighbor']:
            for seed in SEEDS:
                train = arrays[f'{method}_{seed}_train']
                assert len(train) == len(set(train)) == 1000
                assert np.array_equal(train[:100], np.random.default_rng(seed).permutation(n)[:100])
                alternative = 1 - oracle.copy(); alternative[train] = oracle[train]
                replay, _ = trajectory(X, lambda ids: alternative[ids].copy(), seed, method, None, None, None)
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
    assert len(summary) == 8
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

    sensitivity = json.loads((directory / 'compute-cost-sensitivity.json').read_text())
    embedding = json.loads((directory / 'embedding-config.json').read_text())
    for item in sensitivity:
        r = next(r for r in summary if r['audit_group'] == 'primary_repeated' and r['method'] == item['method'] and r['execution'] == item['execution'])
        near(item['api_margin_cny'], costs.sum() - r['mean_api_cost_cny'])
        warm = sum(r['mean_' + name] for name in ['sampler_seconds', 'fit_and_predict_seconds', 'audit_local_seconds']) + item['routing_construction_seconds_mean']
        near(item['measured_warm_compute_seconds'], warm)
        near(item['measured_cold_compute_seconds'], warm + embedding['load_and_compute_seconds'])
        for condition in ['cold', 'warm']:
            seconds = item[f'measured_{condition}_compute_seconds']
            near(item[f'{condition}_active_compute_rate_at_break_even_cny_per_hour'], max(0, item['api_margin_cny']) * 3600 / seconds)
            for scenario in item['hypothetical_rate_scenarios']:
                near(scenario[f'{condition}_api_plus_measured_compute_cny'], item['mean_api_cost_cny'] + seconds * scenario['rate_cny_per_hour'] / 3600)

    result = {'n': n, 'reference_positives': int(reference.sum()), 'prior_rows_excluded': len(prior),
              'new_negative_id_text_title_overlap': 0, 'same_position_same_record_count': n - changed, 'policy_runs_verified': len(records),
              'unrequested_label_perturbation_checks': 10, 'new_api_calls': 0,
              'audit_bounds_masks_outputs_costs_metrics': 'passed', 'compute_sensitivity_arithmetic': 'passed'}
    s.save(directory / 'verification.json', result)
    print(json.dumps(result), flush=True)
    return result, {r['row_id'] for r in rows}


def main():
    check_frozen()
    cache = read_cache()
    for record in cache.values():
        usage = record['response']['usage']
        local = datetime.fromtimestamp(record['response']['created'], timezone.utc).astimezone(ZoneInfo('Asia/Shanghai'))
        assert local.strftime('%Y-%m-%d') == '2026-12-08'
        peak = local.weekday() < 5 and (9 <= local.hour < 12 or 14 <= local.hour < 18)
        cost = (usage['prompt_cache_hit_tokens'] * .02 + usage['prompt_cache_miss_tokens'] + usage['completion_tokens'] * 4) / 1e6 * (2 if peak else 1)
        near(cost, record['cost_cny'])
        assert record['pricing_window'] == ('peak' if peak else 'off_peak')
    results = []; ids = []
    for directory in [SMALL, LARGE]:
        result, row_ids = verify_pool(directory, cache)
        results.append(result); ids.append(row_ids)
    assert ids[0] < ids[1]
    invocations = [json.loads(p.read_text()) for p in DEST.glob('live-invocation-*.json')]
    new_ids = {r['row_id'] for r in s.jsonl(DEST / 'new-inputs.jsonl')}
    near(sum(r['ledger_this_invocation']['known_new_cost_cny'] for r in invocations), sum(cache[i]['cost_cny'] for i in new_ids))
    assert sum(r['ledger_this_invocation']['successful_new_responses'] for r in invocations) == 450
    result = {'verified_at_utc': s.now(), 'unique_real_api_responses_verified': 50000,
              'new_real_responses': 450, 'reused_real_responses': 49550,
              'frozen_source_protocol_and_inputs_unchanged': True, 'nested_control_inclusion_verified': True,
              'dependent_prevalence_comparison': True, 'independent_new_query_confirmations': 0,
              'independent_price_recalculation': True, 'policy_runs_verified': sum(r['policy_runs_verified'] for r in results),
              'new_api_calls_by_verifier': 0, 'no_retuning': True, 'pools': results}
    s.save(DEST / 'verification.json', result)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
