"""Transfer pilot policies and independently validate development-selected policies."""
import argparse
from collections import defaultdict
import csv
from functools import lru_cache
import gzip
import json
import time
from unittest.mock import patch

import toxic_prompt_b_payoff as pilot
import toxic_b_scale_scan as scan
from curation_prepare import encode
import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

ab = scan.ab
OUT = scan.OUT
SCENARIOS = ('dev10k', 'holdout', 'all', 'rare1', 'rare01')
TOLERANCES = (0, 1, 2, 5, 10)
DEFAULT = (1000, 'routing', .03, .90)
COMMON = (200, 'routing', .20, .80)
FULL = (0, 'full_scan', 0., 0.)
SPEC_KEYS = ('budget', 'execution', 'gate', 'audit_target')


def read_csv(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def spec(row):
    return int(row['budget']), row['execution'], float(row['gate']), float(row['audit_target'])


def prior_choices():
    return {(r['method'], int(r['allowed_loss_pp_each'])): spec(r)
            for r in read_csv(scan.PILOT / 'seed-stability.csv') if r['rule'] == 'all_five_seed_means'}


def setup_guides():
    vectors, meta = encode(pilot.GUIDES)
    assert vectors.shape == (8, 384)
    old = OUT / 'guide-vectors.npy'
    if old.exists():
        np.testing.assert_allclose(np.load(old), vectors, atol=1e-6)
        return
    np.save(old, vectors)
    ab.save(OUT / 'guide-config.json', {**meta, 'guides': pilot.GUIDES, 'sha256': ab.toxic.sha(old)})


def load(scenario):
    population, old, dev, holdout = scan.partitions()
    if scenario == 'rare1' or scenario == 'rare01':
        name = 'p1pct/40k' if scenario == 'rare1' else 'p0p1pct/40k'
        rows = ab.toxic.rows_for(name)
    else:
        rows = {'dev10k': dev, 'holdout': holdout, 'all': population}[scenario]
    source_index = scenario if scenario in ('dev10k', 'holdout') else 'all'
    saved = read_csv(OUT / f'observations-{source_index}.csv')
    records = {r['row_id']: r for r in saved}
    assert len(saved) == len(records)
    index = {r['row_id']: i for i, r in enumerate(population)}
    x = pilot.aligned_embeddings(ab.POOL, population)[[index[r['row_id']] for r in rows]]
    gold_map = {r['row_id']: r['reference_label'] for r in ab.toxic.read_jsonl(ab.toxic.DATA / ab.POOL / 'reference-labels.jsonl')}
    picked = [records[r['row_id']] for r in rows]
    assert all(r['content_hash'] == b['content_hash'] for r, b in zip(rows, picked))
    if scenario in ('dev10k', 'holdout'):
        assert len(rows) == len(saved) and all(b['pilot_reuse'] == '0' for b in picked)
    oracle = np.array([int(r['B']) for r in picked])
    gold = np.array([gold_map[r['row_id']] for r in rows])
    costs = np.array([float(r['cost_cny']) for r in picked])
    test_rows = ab.toxic.rows_for(ab.toxic.EVAL)
    test_x = pilot.aligned_embeddings(ab.toxic.EVAL, test_rows)
    test_refs = ab.toxic.read_jsonl(ab.toxic.DATA / ab.toxic.EVAL / 'reference-labels.jsonl')
    assert [r['row_id'] for r in test_refs] == [r['row_id'] for r in test_rows]
    test_y = np.array([r['reference_label'] for r in test_refs])
    assert not {r['content_hash'] for r in rows}.intersection(r['content_hash'] for r in test_rows)
    return rows, x, oracle, gold, costs, test_x, test_y


def specifications(scenario, method):
    if scenario == 'dev10k':
        executions = [('direct_lr', 0.)] + [('routing', gate) for gate in pilot.GATES]
        return {(b, mode, gate, target) for b in pilot.BUDGETS for mode, gate in executions
                for target in (0., *pilot.TARGETS)}
    locked = json.loads((OUT / 'development-choices.json').read_text())
    configs = {c for (m, _), c in prior_choices().items() if m == method}
    configs.update(spec(r) for r in locked['choices'] if r['method'] == method)
    configs.update((DEFAULT, COMMON))
    configs.discard(FULL)
    # Retain the pre-audit outcome for each tested audited strategy.
    return configs | {(b, mode, gate, 0.) for b, mode, gate, _ in configs}


def evaluate(scenario, method):
    dest = OUT / 'evaluation' / scenario / method
    dest.mkdir(parents=True, exist_ok=True)
    mark = dest / 'complete.json'
    if mark.exists():
        completed = json.loads(mark.read_text())
        assert all(ab.toxic.sha(dest / name) == digest for name, digest in completed['outputs'].items())
        print(scenario, method, 'verified existing files.', flush=True)
        return
    requested = specifications(scenario, method)
    got = defaultdict(set)
    for budget, mode, gate, target in sorted(requested):
        got[budget, mode, gate].add(target)
    budgets = sorted({s[0] for s in requested})
    rows, x, oracle, gold, costs, test_x, test_y = load(scenario)
    pplan = json.loads((scan.PILOT / 'plan.json').read_text())
    started = time.perf_counter()
    clusters = query_scores = None
    if method == 'cluster_bandit':
        clusters = MiniBatchKMeans(**pplan['cluster']).fit_predict(x)
    if method == 'query_guided':
        assert ab.toxic.sha(OUT / 'guide-vectors.npy') == json.loads((OUT / 'guide-config.json').read_text())['sha256']
        similarity = x @ np.load(OUT / 'guide-vectors.npy').T
        query_scores = np.c_[similarity[:, :4].max(axis=1), similarity[:, 4:].max(axis=1)]
    setup_seconds = time.perf_counter() - started
    accounting, models, arrays = defaultdict(list), [], {}
    by_budget = {b: [(mode, gate, targets) for (budget, mode, gate), targets in got.items() if budget == b]
                 for b in budgets}
    with gzip.open(dest / 'runs.csv.gz.tmp', 'wt', newline='', compresslevel=2) as out:
        writer = None
        for seed in ab.toxic.SEEDS:
            observed = []

            def query(which):
                observed.extend(int(i) for i in which)
                return oracle[which].copy()

            t = time.perf_counter()
            selected, trace = pilot.sampling.trajectory(x, query, seed, method, clusters, query_scores, None,
                                                       budget=max(budgets))
            seconds = time.perf_counter() - t
            assert np.array_equal(selected, observed) and len(set(observed)) == max(budgets)
            arrays[f'train_{seed}'] = selected
            timing = {s['budget']: s['selection_seconds'] for s in trace}
            for budget in budgets:
                tr = selected[:budget]
                assert np.unique(oracle[tr]).size == 2
                t = time.perf_counter()
                model = LogisticRegression(**pplan['lr']).fit(x[tr], oracle[tr])
                score = model.predict_proba(x)[:, 1]
                fit_seconds = time.perf_counter() - t
                arrays[f'coef_{seed}_{budget}'] = model.coef_[0]
                arrays[f'intercept_{seed}_{budget}'] = model.intercept_
                test = pilot.metrics((model.predict_proba(test_x)[:, 1] >= .5).astype(int), test_y)
                models.append({'seed': seed, 'budget': budget, 'B_positives': int(oracle[tr].sum()),
                               'human_positives': int(gold[tr].sum()), 'test_precision': test['precision'],
                               'test_recall': test['recall'], 'sampler_seconds': seconds - timing[max(budgets)] + timing[budget],
                               'fit_and_query_seconds': fit_seconds})
                for mode, gate, targets in by_budget[budget]:
                    seed_groups = defaultdict(list)
                    for record in pilot.policy_runs(score, mode, gate, tr, seed, oracle, gold, costs):
                        if record['audit_target'] not in targets:
                            continue
                        row = {'budget': budget, 'execution': mode, 'gate': gate, 'seed': seed, **record}
                        if writer is None:
                            writer = csv.DictWriter(out, fieldnames=list(row))
                            writer.writeheader()
                        writer.writerow(row)
                        seed_groups[record['audit_target']].append(record)
                    for target, group in seed_groups.items():
                        assert len(group) == (20 if target else 1)
                        means = {k: float(np.mean([v[k] for v in group])) for k in group[0]
                                 if k not in ('audit_target', 'audit_draw')}
                        accounting[budget, mode, gate, target].append({'seed': seed, **means})
    (dest / 'runs.csv.gz.tmp').replace(dest / 'runs.csv.gz')
    summaries, seeds = [], []
    for config, group in sorted(accounting.items()):
        assert len(group) == 5
        identity = dict(zip(SPEC_KEYS, config))
        seeds.extend({**identity, **r} for r in group)
        stats = {k: float(np.mean([s[k] for s in group])) for k in group[0] if k != 'seed'}
        for k in ('precision', 'recall', 'savings'):
            stats[k + '_seed_min'] = min(s[k] for s in group)
            stats[k + '_seed_max'] = max(s[k] for s in group)
        summaries.append({**identity, **stats})
    assert set(accounting) == requested
    pilot.csv_out(dest / 'policies.csv', summaries)
    pilot.csv_out(dest / 'seed-means.csv', seeds)
    pilot.csv_out(dest / 'models.csv', models)
    np.savez_compressed(dest / 'models.npz', **arrays)
    full = {**pilot.metrics(oracle, gold), 'api_cny': float(costs.sum())}
    files = ['policies.csv', 'seed-means.csv', 'models.csv', 'models.npz', 'runs.csv.gz']
    ab.save(mark, {'scenario': scenario, 'method': method, 'n': len(rows), 'full_B': full,
                   'references': int(gold.sum()), 'B_yes': int(oracle.sum()), 'models': len(models),
                   'policies': len(summaries), 'runs': sum(100 if c[3] else 5 for c in accounting),
                   'local_setup_seconds': setup_seconds, 'seconds': time.perf_counter()-started,
                   'evaluator_sha256': ab.toxic.sha(ab.toxic.ROOT / 'toxic_b_scale_evaluate.py'),
                   'data_ids_sha256': ab.api.digest([r['row_id'] for r in rows]),
                   'outputs': {name: ab.toxic.sha(dest / name) for name in files}})
    print(scenario, method, len(rows), 'rows,', len(summaries), 'policies saved.', flush=True)


def lock_choices():
    choices, sources = [], {}
    for method in pilot.METHODS:
        d = OUT / 'evaluation/dev10k' / method
        full = json.loads((d / 'complete.json').read_text())['full_B']
        rows = read_csv(d / 'policies.csv')
        sources[method] = ab.toxic.sha(d / 'policies.csv')
        for pp in TOLERANCES:
            candidates = [r for r in rows if float(r['audit_target']) > 0 and float(r['api_cny']) < full['api_cny'] - 1e-10
                          and all(float(r[k + '_seed_min']) + pp/100 + 1e-12 >= full[k] for k in ('precision', 'recall'))]
            best = min(candidates, key=lambda r: float(r['api_cny'])) if candidates else None
            choices.append({'method': method, 'allowed_loss_pp_each': pp,
                            **dict(zip(SPEC_KEYS, spec(best) if best else FULL)),
                            'development_savings': float(best['savings']) if best else 0.})
    output = {'development_policy_sha256': sources, 'choices': choices}
    path = OUT / 'development-choices.json'
    if path.exists():
        assert json.loads(path.read_text()) == output
    else:
        ab.save(path, output)
    print('Locked 20 choices using only the 10,000 development comments.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['setup', 'evaluate', 'lock'])
    parser.add_argument('--scenario', choices=SCENARIOS)
    parser.add_argument('--method', choices=pilot.METHODS)
    args = parser.parse_args()
    with threadpool_limits(limits=1), patch.object(pilot.sampling, 'interval', lru_cache(maxsize=150000)(pilot.sampling.interval)):
        if args.action == 'setup':
            setup_guides()
        elif args.action == 'lock':
            lock_choices()
        elif args.scenario and args.method:
            evaluate(args.scenario, args.method)
        else:
            parser.error('evaluate needs --scenario and --method')
