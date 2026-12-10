"""Reuse the frozen evaluator for both prespecified sizes; no retuning or API calls."""
import hashlib
import json
import time

import numpy as np

import deepseek_smoke as s
import fresh_query_evaluate as evaluator
from scale_query import DEST, LARGE, SMALL, summarize


def read_cache():
    cache = {r['row_id']: r for p in (LARGE / 'cache').glob('*.json') for r in [json.loads(p.read_text())]}
    assert len(cache) == 50000 and len({r['response']['id'] for r in cache.values()}) == 50000
    for r in cache.values():
        assert s.inspect_response(r['response'])['prediction'] == r['prediction']
    return cache


def load_pool(directory, cache):
    rows = s.jsonl(directory / 'inputs.jsonl')
    manifest = json.loads((directory / 'manifest.json').read_text())
    reference = {r['row_id']: r['reference_label'] for r in s.jsonl(directory / 'reference-labels.jsonl')}
    assert len(rows) == manifest['n'] and s.digest(rows) == manifest['inputs_sha256']
    for row in rows:
        record = cache[row['row_id']]
        assert record['request_hash'] == s.digest(s.request_for(row)) and record['content_hash'] == row['content_hash']
    oracle = np.array([cache[r['row_id']]['prediction'] for r in rows])
    gold = np.array([reference[r['row_id']] for r in rows])
    costs = np.array([cache[r['row_id']]['cost_cny'] for r in rows])
    X = np.load(directory / 'embeddings.npy')
    assert X.shape == (len(rows), 384) and np.isfinite(X).all()
    assert np.allclose(np.linalg.norm(X, axis=1), 1, atol=1e-5)
    assert json.loads((directory / 'embedding-config.json').read_text())['inputs_sha256'] == s.digest(rows)
    return rows, X, oracle, gold, costs


def local_cost_sensitivity(directory, costs):
    """An explicit active-compute-rate calculation, not a claimed hardware bill."""
    summaries = json.loads((directory / 'policy-summary.json').read_text())
    embedding = json.loads((directory / 'embedding-config.json').read_text())
    models = np.load(directory / 'model-scores-and-training.npz')
    results = []
    for row in summaries:
        if row['audit_group'] != 'primary_repeated':
            continue
        gate_times = []
        for seed in [11, 23, 37, 53, 71]:
            prefix = f"{row['method']}_{seed}"
            if prefix + '_score' not in models:
                gate_times.append(0.); continue
            score = models[prefix + '_score']; train = models[prefix + '_train']
            t = time.perf_counter()
            trained = np.zeros(len(score), bool); trained[train] = True
            if row['execution'] == 'score_routing':
                routed = (~trained) & (score >= .03)
                initial = trained | routed
                prediction = np.zeros(len(score), int)
            else:
                initial = trained.copy(); prediction = (score >= .5).astype(int)
            gate_times.append(time.perf_counter() - t)
        warm = row['mean_sampler_seconds'] + row['mean_fit_and_predict_seconds'] + row['mean_audit_local_seconds'] + float(np.mean(gate_times))
        cold = warm + embedding['load_and_compute_seconds']
        margin = float(costs.sum()) - row['mean_api_cost_cny']
        results.append({
            'method': row['method'], 'execution': row['execution'],
            'mean_api_cost_cny': row['mean_api_cost_cny'], 'api_margin_cny': margin,
            'measured_warm_compute_seconds': warm, 'measured_cold_compute_seconds': cold,
            'routing_construction_seconds_mean': float(np.mean(gate_times)),
            'cold_active_compute_rate_at_break_even_cny_per_hour': max(0., margin) * 3600 / cold,
            'warm_active_compute_rate_at_break_even_cny_per_hour': max(0., margin) * 3600 / warm,
            'hypothetical_rate_scenarios': [
                {'rate_cny_per_hour': rate,
                 'cold_api_plus_measured_compute_cny': row['mean_api_cost_cny'] + cold * rate / 3600,
                 'warm_api_plus_measured_compute_cny': row['mean_api_cost_cny'] + warm * rate / 3600}
                for rate in [1, 5, 10, 25, 50]],
            'interpretation': 'Rates are hypothetical, not vendor quotes. Measured active phases only: embedding model load+compute, sampler, fit/predict, routing construction, audit. Excludes API wait/reserved-machine time, storage, process startup, baseline client CPU and other unmeasured overhead. Not a measured end-to-end monetary bill.',
        })
    s.save(directory / 'compute-cost-sensitivity.json', results)


def main():
    frozen = json.loads((DEST / 'frozen-before-scan.json').read_text())
    for relative, digest in frozen['files'].items():
        assert hashlib.sha256((DEST.parents[1] / relative).read_bytes()).hexdigest() == digest, relative
    cache = read_cache()
    original_out, original_load = evaluator.OUT, evaluator.load
    try:
        for directory in [SMALL, LARGE]:
            evaluator.OUT = directory
            evaluator.load = lambda directory=directory: load_pool(directory, cache)
            evaluator.main()
            _, _, _, _, costs = load_pool(directory, cache)
            local_cost_sensitivity(directory, costs)
            summarize(directory, cache) if directory == SMALL else None
    finally:
        evaluator.OUT, evaluator.load = original_out, original_load
    print('Completed both frozen sizes:20 model fits,840 policy replays; new API calls=0.', flush=True)


if __name__ == '__main__':
    main()
