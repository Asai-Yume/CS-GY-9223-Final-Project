"""Offline cost/quality replay on the 1,200 live Toxic prompt-B responses."""
from collections import defaultdict
import csv
from functools import lru_cache
import gzip
import json
import math
import time
from unittest.mock import patch

import toxic_prompt_ab as ab
import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

import curation_study as sampling
from curation_prepare import canonical, encode
from proxy_pilot import metrics
from scan_toxic import cost_for

OUT = ab.toxic.ROOT / 'artifacts/toxic-prompt-b-payoff-v1'
METHODS = ('random', 'nearest_neighbor', 'cluster_bandit', 'query_guided')
BUDGETS = (100, 150, 200, 300, 500, 750, 1000)
GATES = (.03, .05, .10, .15, .20, .30, .40, .50)
TARGETS = (.70, .80, .90)
GUIDES = [
    "A commenter directly insults someone's intelligence or character.",
    "A commenter degrades a group of people on the basis of their identity.",
    "A commenter threatens another person or wishes them harm.",
    "A hostile personal attack tries to drive another participant out of the discussion.",
    "A commenter strongly criticizes a policy or argument and explains the disagreement.",
    "A commenter reports or rejects someone else's offensive words.",
    "A commenter uses a swear word to express excitement or frustration about a situation.",
    "A commenter gives a factual account of a conflict without attacking a person.",
]


def freeze():
    defaults = json.loads((ab.toxic.OUT / 'plan.json').read_text())
    plan = {
        'source_plan_sha256': ab.toxic.sha(ab.OUT / 'plan.json'),
        'source_results_sha256': ab.toxic.sha(ab.OUT / 'results.json'),
        'source': '1,200 identical comments and only the verified arm-B answers and usage',
        'methods': METHODS, 'model_seeds': ab.toxic.SEEDS, 'budgets': BUDGETS, 'gates': GATES,
        'lr': defaults['lr'], 'lr_threshold': .5, 'query_guides': GUIDES,
        'cluster': {'n_clusters': 50, 'random_state': 20261208, 'n_init': 3, 'batch_size': 1024},
        'audit_targets_relative_to_B': TARGETS, 'audit_draws': 20, 'no_audit_also_measured': True,
        'same_policy_comparison': {'budget': 200, 'execution': 'routing', 'gate': .20, 'audit_target': .80},
        'original_operating_point': {'budget': 1000, 'execution': 'routing', 'gate': .03, 'audit_target': .90},
        'frontier': 'For each method minimize mean API cost among audited policies with both mean human metrics no more than 0, 1, 2, 5 or 10 pp below Full B. Exploratory on this pool.',
        'cost': 'Each paid row is charged once, using its B token usage. Embeddings and other local costs are reported separately.',
    }
    path = OUT / 'plan.json'
    if path.exists():
        assert json.loads(path.read_text()) == json.loads(json.dumps(plan))
    else:
        ab.save(path, plan)
    return plan


def aligned_embeddings(setting, rows):
    directory = ab.toxic.OUT / setting
    config = json.loads((directory / 'embedding-config.json').read_text())
    assert config['inputs_sha256'] == ab.api.digest(rows)
    assert config['vectors_sha256'] == ab.toxic.sha(directory / 'embeddings.npy')
    values = np.load(directory / 'embeddings.npy', mmap_mode='r')
    assert values.shape == (len(rows), 384)
    return values


def load_inputs():
    population = ab.toxic.rows_for(ab.POOL)
    all_x = aligned_embeddings(ab.POOL, population)
    by_id = {r['row_id']: i for i, r in enumerate(population)}
    rows, _ = ab.prepare()
    ids = [by_id[r['row_id']] for r in rows]
    x = all_x[ids]
    refs = {r['row_id']: r['reference_label'] for r in
            ab.toxic.read_jsonl(ab.toxic.DATA / ab.POOL / 'reference-labels.jsonl')}
    gold = np.array([refs[r['row_id']] for r in rows])
    with (ab.OUT / 'paired-predictions.csv').open() as stream:
        paired = {r['row_id']: r for r in csv.DictReader(stream)}
    oracle, costs = [], []
    for row in rows:
        result = paired[row['row_id']]
        paths = [p for p in ab.attempt_paths(row, 'B') if p.exists()]
        assert len(paths) == 1
        record = json.loads(paths[0].read_text())
        assert record['arm'] == 'B' and record['row_id'] == row['row_id']
        assert record['content_hash'] == row['content_hash']
        assert record['request_hash'] == ab.api.digest(ab.payload(row, 'B'))
        assert record['response']['id'] == result['B_response_id']
        assert ab.prediction(record) == int(result['B']) and int(result['reference']) == refs[row['row_id']]
        oracle.append(int(result['B']))
        costs.append(cost_for(record['response'])[0])
    oracle, costs = np.array(oracle), np.array(costs)
    full = metrics(oracle, gold)
    official = json.loads((ab.OUT / 'results.json').read_text())
    assert all(full[k] == v for k, v in official['metrics']['B'].items())
    assert math.isclose(costs.sum(), official['cost_and_usage']['B']['known_cost_cny'])
    test_rows = ab.toxic.rows_for(ab.toxic.EVAL)
    test_x = aligned_embeddings(ab.toxic.EVAL, test_rows)
    test_refs = ab.toxic.read_jsonl(ab.toxic.DATA / ab.toxic.EVAL / 'reference-labels.jsonl')
    assert [r['row_id'] for r in test_refs] == [r['row_id'] for r in test_rows]
    assert {canonical(r['text']) for r in rows}.isdisjoint(canonical(r['text']) for r in test_rows)
    test_y = np.array([r['reference_label'] for r in test_refs])
    assert len(test_y) == 20000 and test_y.sum() == 1649
    return rows, x, oracle, gold, costs, test_x, test_y


def policy_row(pred, oracle, gold, costs, trained, routed, audited, fallback, target, draw, accepted):
    stage_masks = (trained, routed, audited, fallback)
    paid = trained | routed | audited | fallback
    assert sum(int(mask.sum()) for mask in stage_masks) == paid.sum()
    output = pred.copy()
    output[paid] = oracle[paid]
    cost = float(costs[paid].sum())
    human = metrics(output, gold)
    agreement = metrics(output, oracle)
    result = {'audit_target': target, 'audit_draw': draw, 'accepted': accepted,
              'paid_rows': int(paid.sum()), 'census': int(paid.all()), 'api_cny': cost,
              'margin_cny': float(costs.sum() - cost), 'savings': 1 - cost / costs.sum(),
              **{k: human[k] for k in ('precision', 'recall', 'f1', 'tp', 'fp', 'fn', 'tn')},
              'oracle_precision': agreement['precision'], 'oracle_recall': agreement['recall']}
    for name, mask in zip(('training', 'routing', 'audit', 'fallback'), stage_masks):
        result[name + '_rows'] = int(mask.sum())
        result[name + '_cny'] = float(costs[mask].sum())
    assert abs(sum(result[k + '_cny'] for k in ('training', 'routing', 'audit', 'fallback')) - cost) < 1e-12
    return result, output, paid


def policy_runs(score, mode, gate, train, seed, oracle, gold, costs):
    trained = np.zeros(len(oracle), bool)
    trained[train] = True
    empty = np.zeros_like(trained)
    routed = ((~trained) & (score >= gate)) if mode == 'routing' else empty
    initial = trained | routed
    pred = np.zeros_like(oracle) if mode == 'routing' else (score >= .5).astype(int)
    pred[initial] = oracle[initial]
    yield policy_row(pred, oracle, gold, costs, trained, routed, empty, empty, 0., -1, 0)[0]
    strata = [np.flatnonzero((~initial) & (pred == v)) for v in (0, 1)]
    for rep in range(20):
        audit_seed = 900000 + seed * 100 + rep
        baseline, old_output, old_paid = sampling.audit_output(
            pred, np.flatnonzero(initial), oracle, gold, costs, audit_seed, len(train))
        order = [np.random.default_rng(np.random.SeedSequence([audit_seed, len(train), 1 - v])).permutation(ids)
                 for v, ids in enumerate(strata)]
        for target in TARGETS:
            # Targets <= .90 use a prefix of the original audit's exact same looks.
            stop = next((look for look in baseline['looks'] if look['precision_lower'] >= target
                         and look['recall_lower'] >= target), None)
            fraction = stop['fraction'] if stop else 1.
            audited = np.zeros_like(trained)
            for ordered in order:
                audited[ordered[:math.ceil(len(ordered) * fraction)]] = True
            fallback = empty if stop else ~(initial | audited)
            result, output, paid = policy_row(pred, oracle, gold, costs, trained, routed, audited,
                                              fallback, target, rep, int(stop is not None))
            if mode == 'routing':
                assert not np.any((output == 1) & (oracle == 0))
            if target == .90:
                assert np.array_equal(output, old_output) and np.array_equal(paid, old_paid)
                assert bool(result['accepted']) == baseline['audit_pass']
                assert abs(result['api_cny'] - baseline['logical_api_cost_cny']) < 1e-12
            yield result


def csv_out(path, rows):
    with path.open('w', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run():
    plan = freeze()
    rows, x, oracle, gold, costs, test_x, test_y = load_inputs()
    # Measure cold local embedding time on these actual comments, while fitting on the original fixed vectors.
    cold_x, cold_meta = encode([r['text'] for r in rows])
    assert np.min((x * cold_x).sum(axis=1)) > .999
    guides, guide_meta = encode(GUIDES)
    similarities = x @ guides.T
    query_scores = np.c_[similarities[:, :4].max(axis=1), similarities[:, 4:].max(axis=1)]
    start = time.perf_counter()
    clusters = MiniBatchKMeans(**plan['cluster']).fit_predict(x)
    cluster_seconds = time.perf_counter() - start
    full = {**metrics(oracle, gold), 'api_cny': float(costs.sum()), 'paid_rows': len(rows)}
    model_rows, summaries = [], []
    selections = {}
    with gzip.open(OUT / 'policy-runs.csv.gz.tmp', 'wt', newline='') as out:
        writer = None
        for method in METHODS:
            grouped = defaultdict(list)
            for seed in ab.toxic.SEEDS:
                observed = []

                def query(indices):
                    observed.extend(int(i) for i in indices)
                    return oracle[indices].copy()

                start = time.perf_counter()
                selected, trace = sampling.trajectory(x, query, seed, method, clusters, query_scores, None,
                                                      budget=max(BUDGETS))
                seconds = time.perf_counter() - start
                assert np.array_equal(selected, observed) and len(set(observed)) == max(BUDGETS)
                selections[f'{method}_{seed}'] = selected
                for budget in BUDGETS:
                    train = selected[:budget]
                    assert len(np.unique(oracle[train])) == 2
                    start = time.perf_counter()
                    lr = LogisticRegression(**plan['lr']).fit(x[train], oracle[train])
                    score = lr.predict_proba(x)[:, 1]
                    fit_seconds = time.perf_counter() - start
                    test = metrics((lr.predict_proba(test_x)[:, 1] >= .5).astype(int), test_y)
                    # The initial labels / setup precede the trajectory's internal timer.
                    trace_seconds = {s['budget']: s['selection_seconds'] for s in trace}
                    sampler_seconds = seconds - trace_seconds[max(BUDGETS)] + trace_seconds[budget]
                    model_rows.append({'method': method, 'budget': budget, 'seed': seed,
                                       'training_B_yes': int(oracle[train].sum()),
                                       'training_reference_yes': int(gold[train].sum()),
                                       'standalone_precision': test['precision'], 'standalone_recall': test['recall'],
                                       'standalone_f1': test['f1'], 'sampler_seconds': sampler_seconds,
                                       'fit_and_query_predict_seconds': fit_seconds})
                    for mode, gate in [('direct_lr', 0.)] + [('routing', g) for g in GATES]:
                        identity = {'method': method, 'budget': budget, 'execution': mode, 'gate': gate, 'seed': seed}
                        for rec in policy_runs(score, mode, gate, train, seed, oracle, gold, costs):
                            row = {**identity, **rec}
                            if writer is None:
                                writer = csv.DictWriter(out, fieldnames=list(row))
                                writer.writeheader()
                            writer.writerow(row)
                            grouped[budget, mode, gate, rec['audit_target']].append(row)
            for (budget, mode, gate, target), group in grouped.items():
                assert len(group) == (100 if target else 5)
                common = {'method': method, 'budget': budget, 'execution': mode, 'gate': gate,
                          'audit_target': target, 'runs': len(group)}
                keys = list(group[0])[7:]
                common.update({k: float(np.mean([r[k] for r in group])) for k in keys})
                for name in ('savings', 'precision', 'recall'):
                    seed_means = [np.mean([r[name] for r in group if r['seed'] == seed]) for seed in ab.toxic.SEEDS]
                    common[name + '_seed_min'] = float(min(seed_means))
                    common[name + '_seed_max'] = float(max(seed_means))
                summaries.append(common)
            print(f'{method} finished.', flush=True)
    (OUT / 'policy-runs.csv.gz.tmp').replace(OUT / 'policy-runs.csv.gz')
    np.savez_compressed(OUT / 'training-indices.npz', **selections)
    csv_out(OUT / 'models.csv', model_rows)
    csv_out(OUT / 'policies.csv', summaries)
    margins = []
    for method in METHODS:
        for tolerance in (0, 1, 2, 5, 10):
            options = [r for r in summaries if r['method'] == method and r['audit_target'] > 0
                       and r['precision'] + tolerance / 100 + 1e-12 >= full['precision']
                       and r['recall'] + tolerance / 100 + 1e-12 >= full['recall']]
            if options:
                best = min(options, key=lambda r: r['api_cny'])
                margins.append({'method': method, 'allowed_loss_pp_each': tolerance, **best})
    csv_out(OUT / 'observed-frontier.csv', margins)
    ab.save(OUT / 'summary.json', {
        'full_B': full, 'source_rows': len(rows), 'reference_positives': int(gold.sum()),
        'model_fits': len(model_rows), 'policy_configurations': len(summaries),
        'policy_runs': sum(r['runs'] for r in summaries), 'new_api_requests': 0, 'new_api_cny': 0,
        'cold_embedding_measurement': cold_meta, 'guide_encoding_measurement': guide_meta,
        'cluster_setup_seconds': cluster_seconds, 'standalone_evaluation_rows': len(test_y),
        'standalone_evaluation_positives': int(test_y.sum()),
    })


if __name__ == '__main__':
    with threadpool_limits(limits=1), patch.object(sampling, 'interval', lru_cache(maxsize=100000)(sampling.interval)):
        run()
