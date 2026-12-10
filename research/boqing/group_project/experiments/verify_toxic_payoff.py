"""Independently check coefficients, row-level outputs, stages and API accounting."""
import csv
import json
import math

import toxic_experiment as p
import deepseek_smoke as s
import numpy as np
from scipy.special import expit

from proxy_pilot import metrics
from scan_toxic import read_cache, cost_for


def main():
    cache = read_cache()
    assert len(cache) == 49880
    assert len({r['response']['id'] for r in cache.values()}) == 49880
    responses = [raw for r in cache.values() for raw in p.all_responses(r)]
    assert len({raw['id'] for raw in responses}) == len(responses)
    for raw in responses:
        u = raw['usage']
        assert u['prompt_cache_hit_tokens'] + u['prompt_cache_miss_tokens'] == u['prompt_tokens']
        assert u['prompt_tokens'] + u['completion_tokens'] == u['total_tokens']
        assert not raw['choices'][0]['message'].get('reasoning_content')
        assert not u.get('completion_tokens_details', {}).get('reasoning_tokens', 0)
    for r in cache.values():
        assert s.inspect_response(p.label_response(r))['prediction'] == r['prediction']
        assert abs(sum(cost_for(raw)[0] for raw in p.all_responses(r)) - r['cost_cny']) < 1e-12
        assert r['predicate_id'] == 'comment_is_toxic_v1'
    test_X = np.load(p.OUT / p.EVAL / 'embeddings.npy')
    test_y = np.array([r['reference_label'] for r in s.jsonl(p.DATA / p.EVAL / 'reference-labels.jsonl')])
    results = []
    for setting in p.SETTINGS:
        directory = p.OUT / setting
        rows = p.rows_for(setting); n = len(rows)
        oracle = np.array([cache[r['row_id']]['prediction'] for r in rows])
        costs = np.array([cache[r['row_id']]['cost_cny'] for r in rows])
        gold = np.array([r['reference_label'] for r in s.jsonl(p.DATA / setting / 'reference-labels.jsonl')])
        for row in rows:
            assert cache[row['row_id']]['request_hash'] == s.digest(p.request_for(row))
            record = cache[row['row_id']]
            if 'format_repair' in record:
                assert record['format_repair']['request'] == p.repair_request_for(row)
                assert record['format_repair']['request_hash'] == s.digest(p.repair_request_for(row))
        X = np.load(directory / 'embeddings.npy')
        models = np.load(directory / 'models.npz')
        masks = np.load(directory / 'policy-masks.npz')
        runs = list(csv.DictReader((directory / 'policy-runs.csv').open()))
        model_rows = list(csv.DictReader((directory / 'model-diagnostics.csv').open()))
        assert len(runs) == 420 and len(model_rows) == 10
        for r in model_rows:
            prefix = f"{r['method']}_{r['seed']}"
            train = models[prefix + '_train']
            assert len(train) == len(set(train)) == 1000
            assert np.array_equal(train[:100], np.random.default_rng(int(r['seed'])).permutation(n)[:100])
            assert int(oracle[train].sum()) == int(r['training_oracle_positives'])
            one_class = np.unique(oracle[train]).size < 2
            assert (r['one_class'] == 'True') == one_class
            if one_class:
                assert r['lr_test_precision'] == '' and r['lr_test_recall'] == ''
                continue
            coef, intercept = models[prefix + '_coef'][0], models[prefix + '_intercept'][0]
            score = expit(X @ coef + intercept)
            test_score = expit(test_X @ coef + intercept)
            assert np.allclose(score, models[prefix + '_score'], atol=1e-10, rtol=1e-10)
            assert np.allclose(test_score, models[prefix + '_test_score'], atol=1e-10, rtol=1e-10)
            measured = metrics((test_score >= .5).astype(int), test_y)
            for name, value in measured.items():
                assert (r['lr_test_' + name] == '') if value is None else abs(float(r['lr_test_' + name]) - value) < 1e-10
        for index, r in enumerate(runs):
            prefix = f"{r['method']}_{r['model_seed']}"
            train = models[prefix + '_train']
            values = {name: np.unpackbits(masks[name][index])[:n].astype(bool) for name in masks.files}
            stages = ['training', 'routing', 'audit', 'fallback']
            assert np.array_equal(np.flatnonzero(values['training']), np.sort(train))
            assert np.all(sum(values[name].astype(int) for name in stages) <= 1)
            assert np.array_equal(values['known'], np.logical_or.reduce([values[name] for name in stages]))
            one_class = r['one_class'] == 'True'
            expected_routing = np.zeros(n, bool)
            prediction = np.zeros(n, int)
            if not one_class:
                score = models[prefix + '_score']
                if r['execution'] == 'score_routing':
                    expected_routing = (~values['training']) & (score >= .03)
                else:
                    prediction = (score >= .5).astype(int)
            assert np.array_equal(expected_routing, values['routing'])
            initial = values['training'] | values['routing']
            prediction[initial] = oracle[initial]
            if not one_class:
                reconstructed_audit = np.zeros(n, bool)
                for stratum, value in [(0, 1), (1, 0)]:
                    candidates = np.flatnonzero((~initial) & (prediction == value))
                    order = np.random.default_rng(np.random.SeedSequence([int(r['audit_seed']), 1000, stratum])).permutation(candidates)
                    reconstructed_audit[order[:math.ceil(len(order) * float(r['stop_fraction']))]] = True
                assert np.array_equal(reconstructed_audit, values['audit'])
            output = prediction.copy(); output[values['known']] = oracle[values['known']]
            assert np.array_equal(output, values['output'])
            measured = metrics(output, gold)
            for name, value in measured.items():
                assert (r['final_reference_' + name] == '') if value is None else abs(float(r['final_reference_' + name]) - value) < 1e-10
            for name in stages:
                assert int(values[name].sum()) == int(r[name + '_labels'])
                assert abs(float(costs[values[name]].sum()) - float(r[name + '_cost_cny'])) < 1e-10
            assert abs(float(costs[values['known']].sum()) - float(r['api_cost_cny'])) < 1e-10
            assert int(values['known'].sum()) == int(r['unique_oracle_labels'])
            assert (r['census'] == 'True') == bool(values['known'].all())
        results.append({'setting': setting, 'model_attempts': len(model_rows), 'policy_runs': len(runs), 'passed': True})
    live = [json.loads(path.read_text()) for path in (p.OUT).glob('live-invocation-*.json')]
    repair_ledger = json.loads((p.OUT / 'format-repair-ledger.json').read_text())
    successes = sum(r['cost_cny'] for r in cache.values())
    assert abs(sum(run['ledger']['known_new_cost_cny'] for run in live) + repair_ledger['known_new_cost_cny'] - successes) < 1e-8
    result = {'at_utc': s.now(), 'passed': True, 'settings': results,
              'real_unique_cached_responses': len(cache), 'successful_api_cost_cny': successes,
              'api_attempts': sum(run['ledger']['new_requests'] for run in live) + repair_ledger['new_requests'],
              'format_repaired_rows': sum('format_repair' in r for r in cache.values()),
              'successful_http_responses': sum(len(p.all_responses(r)) for r in cache.values()),
              'http_failures': sum(run['ledger']['http_failures'] for run in live),
              'parse_failures': sum(run['ledger']['parse_failures'] for run in live),
              'checks': ['exact request identity', 'non-thinking yes/no and token usage',
                         'CNY recomputation', 'model coefficients versus predictions',
                         'standalone LR metrics', 'audit row selection', 'final predictions',
                         'disjoint stage ledger and census', 'actual spending versus policy replay']}
    s.save(p.OUT / 'verification.json', result)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
