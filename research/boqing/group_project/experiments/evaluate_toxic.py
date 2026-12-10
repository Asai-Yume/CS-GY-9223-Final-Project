"""Fixed-policy toxic replay with separate standalone LR and final-query metrics."""
import argparse
import json
import math
import time
import warnings

import toxic_experiment as p
import deepseek_smoke as s
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from confidence_routing import save_csv
from curation_study import trajectory, audit_output
from proxy_pilot import metrics
from scan_toxic import cost_for

STAGES = ['training', 'routing', 'audit', 'fallback']


def load(setting, cache):
    rows = p.rows_for(setting)
    refs = s.jsonl(p.DATA / setting / 'reference-labels.jsonl')
    assert [r['row_id'] for r in refs] == [r['row_id'] for r in rows]
    for row in rows:
        r = cache[row['row_id']]
        assert r['request_hash'] == s.digest(p.request_for(row))
        assert r['content_hash'] == row['content_hash']
        if 'format_repair' in r:
            assert r['format_repair']['request'] == p.repair_request_for(row)
            assert r['format_repair']['request_hash'] == s.digest(p.repair_request_for(row))
        assert s.inspect_response(p.label_response(r))['prediction'] == r['prediction']
        assert abs(sum(cost_for(raw)[0] for raw in p.all_responses(r)) - r['cost_cny']) < 1e-12
    X = np.load(p.OUT / setting / 'embeddings.npy')
    meta = json.loads((p.OUT / setting / 'embedding-config.json').read_text())
    assert meta['inputs_sha256'] == s.digest(rows)
    assert meta['vectors_sha256'] == p.sha(p.OUT / setting / 'embeddings.npy')
    assert X.shape == (len(rows), 384) and np.isfinite(X).all()
    assert np.allclose(np.linalg.norm(X, axis=1), 1, atol=1e-5)
    oracle = np.array([cache[r['row_id']]['prediction'] for r in rows])
    gold = np.array([r['reference_label'] for r in refs])
    costs = np.array([cache[r['row_id']]['cost_cny'] for r in rows])
    return rows, X, oracle, gold, costs


def passing(m):
    return (m['precision'] or 0) >= .9 and (m['recall'] or 0) >= .9


def evaluate(setting, cache):
    directory = p.OUT / setting
    if (directory / 'evaluation-complete.json').exists():
        done = json.loads((directory / 'evaluation-complete.json').read_text())
        assert done['evaluator_sha256'] == p.sha(p.ROOT / 'evaluate_toxic.py')
        for name, digest in done['files'].items():
            assert p.sha(directory / name) == digest
        print('Existing completed evaluation verified:', setting, flush=True)
        return
    rows, X, oracle, gold, costs = load(setting, cache)
    eval_rows = p.rows_for(p.EVAL)
    test_X = np.load(p.OUT / p.EVAL / 'embeddings.npy')
    meta = json.loads((p.OUT / p.EVAL / 'embedding-config.json').read_text())
    assert meta['inputs_sha256'] == s.digest(eval_rows)
    assert meta['vectors_sha256'] == p.sha(p.OUT / p.EVAL / 'embeddings.npy')
    test_y = np.array([r['reference_label'] for r in s.jsonl(p.DATA / p.EVAL / 'reference-labels.jsonl')])
    assert test_X.shape == (20000, 384) and test_y.sum() == json.loads((p.DATA / p.EVAL / 'manifest.json').read_text())['positives']
    assert {r['row_id'] for r in rows}.isdisjoint(r['row_id'] for r in eval_rows)
    plan = json.loads((p.OUT / 'plan.json').read_text())
    assert plan['training_budget'] == 1000 and plan['routing_threshold'] == .03
    records, model_records, traces, looks = [], [], [], []
    arrays = {}
    masks = {stage: [] for stage in STAGES + ['known', 'output']}
    started_all = time.perf_counter()
    with threadpool_limits(limits=1):
        for method in plan['methods']:
            for seed in p.SEEDS:
                observed_ids = []

                def query(ids):
                    observed_ids.extend(int(i) for i in ids)
                    return oracle[ids].copy()

                started = time.perf_counter()
                train, trace = trajectory(X, query, seed, method, None, None, None, budget=1000)
                sampler_seconds = time.perf_counter() - started
                assert len(train) == len(set(observed_ids)) == len(observed_ids) == 1000
                assert np.array_equal(train, observed_ids)
                prefix = f'{method}_{seed}'
                arrays[prefix + '_train'] = train
                traces.append({'method': method, 'seed': seed, 'trace': trace,
                               'training_row_ids': [rows[i]['row_id'] for i in train]})
                trained = np.zeros(len(X), bool); trained[train] = True
                one_class = np.unique(oracle[train]).size < 2
                score = None; fit_seconds = 0.; test_seconds = 0.; convergence = False
                test_metrics = {name: None for name in ['precision', 'recall', 'f1', 'tp', 'fp', 'tn', 'fn', 'fpr']}
                if not one_class:
                    started = time.perf_counter()
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter('always', ConvergenceWarning)
                        model = LogisticRegression(**plan['lr'])
                        model.fit(X[train], oracle[train])
                        score = model.predict_proba(X)[:, 1]
                    fit_seconds = time.perf_counter() - started
                    convergence = any(issubclass(w.category, ConvergenceWarning) for w in caught)
                    started = time.perf_counter()
                    test_score = model.predict_proba(test_X)[:, 1]
                    test_seconds = time.perf_counter() - started
                    test_metrics = metrics((test_score >= .5).astype(int), test_y)
                    arrays[prefix + '_score'] = score
                    arrays[prefix + '_test_score'] = test_score
                    arrays[prefix + '_coef'] = model.coef_
                    arrays[prefix + '_intercept'] = model.intercept_
                    assert np.isfinite(score).all() and np.isfinite(test_score).all()
                model_record = {
                    'setting': setting, 'method': method, 'seed': seed, 'training_budget': 1000,
                    'training_oracle_positives': int(oracle[train].sum()),
                    'training_reference_positives': int(gold[train].sum()),
                    'one_class': one_class, 'convergence_warning': convergence,
                    'sampler_seconds': sampler_seconds, 'fit_and_predict_seconds': fit_seconds,
                    'research_evaluation_seconds': test_seconds,
                    'evaluation_rows': 20000, 'evaluation_reference_prevalence': float(test_y.mean()),
                    **{'lr_test_' + name: value for name, value in test_metrics.items()},
                }
                model_records.append(model_record)
                raw = (score >= .5).astype(int) if score is not None else None
                lr_untrained = metrics(raw[~trained], gold[~trained]) if raw is not None else None
                for execution in ['direct_proxy', 'score_routing']:
                    routed = (~trained) & (score >= .03) if score is not None and execution == 'score_routing' else np.zeros(len(X), bool)
                    initial = trained | routed
                    prediction = raw.copy() if raw is not None and execution == 'direct_proxy' else np.zeros(len(X), int)
                    prediction[initial] = oracle[initial]
                    pre = metrics(prediction, gold) if not one_class else None
                    pre_untrained = metrics(prediction[~trained], gold[~trained]) if not one_class else None
                    for replicate in [-1] + list(range(20)):
                        audit_seed = seed if replicate == -1 else 900000 + seed * 100 + replicate
                        started = time.perf_counter()
                        audited = np.zeros(len(X), bool)
                        if one_class:
                            output = oracle.copy(); paid = np.ones(len(X), bool); fallback = ~trained
                            audit = {'audit_pass': False, 'fallback': True, 'looks': []}
                        else:
                            audit, output, paid = audit_output(prediction, np.flatnonzero(initial), oracle,
                                                              gold, costs, audit_seed, 1000)
                            fraction = audit['looks'][-1]['fraction']
                            for stratum, value in [(0, 1), (1, 0)]:
                                candidates = np.flatnonzero((~initial) & (prediction == value))
                                order = np.random.default_rng(np.random.SeedSequence([audit_seed, 1000, stratum])).permutation(candidates)
                                audited[order[:math.ceil(len(order) * fraction)]] = True
                            fallback = paid & (~initial) & (~audited)
                        audit_seconds = time.perf_counter() - started
                        stage_masks = dict(zip(STAGES, [trained, routed, audited, fallback]))
                        assert np.all(sum(mask.astype(int) for mask in stage_masks.values()) <= 1)
                        assert np.array_equal(paid, trained | routed | audited | fallback)
                        assert np.array_equal(output[paid], oracle[paid])
                        assert np.array_equal(output[~paid], prediction[~paid])
                        final = metrics(output, gold); final_oracle = metrics(output, oracle)
                        record = {
                            'run_id': len(records), 'setting': setting, 'method': method,
                            'execution': execution, 'model_seed': seed, 'audit_seed': audit_seed,
                            'audit_replicate': replicate, 'primary': replicate >= 0,
                            'one_class': one_class, 'audit_pass': audit['audit_pass'],
                            'fallback': audit['fallback'], 'stop_fraction': audit['looks'][-1]['fraction'] if audit['looks'] else None,
                            'unique_oracle_labels': int(paid.sum()), 'census': bool(paid.all()),
                            'api_cost_cny': float(costs[paid].sum()),
                            'api_savings_fraction': 1 - float(costs[paid].sum() / costs.sum()),
                            'reference_quality_pass': passing(final), 'oracle_quality_pass': passing(final_oracle),
                            'audit_local_seconds': audit_seconds,
                            'local_compute_cost_cny': None,
                            'differences_from_full_oracle': int((output != oracle).sum()),
                            'routing_corrected_errors': int((routed & (raw != gold) & (prediction == gold)).sum()) if raw is not None else None,
                            'routing_introduced_errors': int((routed & (raw == gold) & (prediction != gold)).sum()) if raw is not None else None,
                        }
                        metric_groups = [('pre_reference', pre), ('final_reference', final),
                                         ('final_oracle', final_oracle), ('lr_untrained', lr_untrained),
                                         ('pre_untrained', pre_untrained),
                                         ('final_untrained', metrics(output[~trained], gold[~trained]))]
                        for prefix_name, measured in metric_groups:
                            for name in final:
                                record[prefix_name + '_' + name] = measured[name] if measured is not None else None
                        for name, mask in stage_masks.items():
                            record[name + '_labels'] = int(mask.sum())
                            record[name + '_cost_cny'] = float(costs[mask].sum())
                            if name in ['audit', 'fallback']:
                                record[name + '_corrected_errors'] = int((mask & (prediction != gold) & (output == gold)).sum()) if not one_class else None
                                record[name + '_introduced_errors'] = int((mask & (prediction == gold) & (output != gold)).sum()) if not one_class else None
                        assert abs(sum(record[name + '_cost_cny'] for name in STAGES) - record['api_cost_cny']) < 1e-12
                        for name, mask in {**stage_masks, 'known': paid, 'output': output.astype(bool)}.items():
                            masks[name].append(np.packbits(mask))
                        looks.append({'run_id': record['run_id'], 'looks': audit['looks']})
                        records.append(record)
                print('Evaluated', setting, method, seed, 'training positives', int(oracle[train].sum()), flush=True)
    save_csv(directory / 'policy-runs.csv', records)
    save_csv(directory / 'model-diagnostics.csv', model_records)
    np.savez_compressed(directory / 'models.npz', **arrays)
    np.savez_compressed(directory / 'policy-masks.npz', **{name: np.stack(values) for name, values in masks.items()})
    s.save(directory / 'trajectories.json', traces)
    s.save(directory / 'audit-looks.json', looks)
    summaries = []
    for method in plan['methods']:
        ms = [r for r in model_records if r['method'] == method]
        for execution in ['direct_proxy', 'score_routing']:
            rs = [r for r in records if r['primary'] and r['method'] == method and r['execution'] == execution]
            summary = {'setting': setting, 'method': method, 'execution': execution,
                       'models': len(ms), 'trained_models': sum(not r['one_class'] for r in ms), 'runs': len(rs),
                       'census_count': sum(r['census'] for r in rs),
                       'reference_quality_pass_count': sum(r['reference_quality_pass'] for r in rs),
                       'oracle_quality_pass_count': sum(r['oracle_quality_pass'] for r in rs),
                       'full_cost_cny': float(costs.sum()),
                       'full_reference_precision': metrics(oracle, gold)['precision'],
                       'full_reference_recall': metrics(oracle, gold)['recall']}
            for name in ['precision', 'recall', 'f1']:
                vals = [r['lr_test_' + name] for r in ms if r['lr_test_' + name] is not None]
                summary['lr_test_' + name + '_mean'] = float(np.mean(vals)) if vals else None
                summary['lr_test_' + name + '_valid_models'] = len(vals)
            for name in ['api_cost_cny', 'api_savings_fraction', 'unique_oracle_labels',
                         'final_reference_precision', 'final_reference_recall', 'final_reference_f1',
                         'audit_local_seconds'] + [stage + suffix for stage in STAGES for suffix in ['_labels', '_cost_cny']]:
                vals = [r[name] for r in rs if r[name] is not None]
                summary[name + '_mean'] = float(np.mean(vals)) if vals else None
                summary[name + '_min'] = min(vals) if vals else None
                summary[name + '_max'] = max(vals) if vals else None
            summary['sampler_seconds_mean'] = float(np.mean([r['sampler_seconds'] for r in ms]))
            summary['fit_and_predict_seconds_mean'] = float(np.mean([r['fit_and_predict_seconds'] for r in ms]))
            summary['training_positives_mean'] = float(np.mean([r['training_oracle_positives'] for r in ms]))
            summaries.append(summary)
    s.save(directory / 'summary.json', summaries)
    save_csv(directory / 'summary.csv', summaries)
    generated = ['policy-runs.csv', 'model-diagnostics.csv', 'models.npz', 'policy-masks.npz',
                 'trajectories.json', 'audit-looks.json', 'summary.json', 'summary.csv']
    s.save(directory / 'evaluation-complete.json', {
        'at_utc': s.now(), 'evaluator_sha256': p.sha(p.ROOT / 'evaluate_toxic.py'),
        'data_inputs_sha256': s.digest(rows), 'plan_sha256': p.sha(p.OUT / 'plan.json'),
        'model_attempts': 10, 'policy_runs': len(records), 'primary_policy_runs': 400,
        'wall_seconds': time.perf_counter() - started_all, 'new_api_calls': 0,
        'files': {name: p.sha(directory / name) for name in generated}})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--setting', choices=p.SETTINGS)
    args = parser.parse_args()
    settings = [args.setting] if args.setting else p.SETTINGS
    cached = {}
    for setting in settings:
        scan = json.loads((p.OUT / setting / 'full-scan-summary.json').read_text())
        assert scan['complete'], setting
        for row in p.rows_for(setting):
            path = p.OUT / 'cache' / (s.digest(p.request_for(row)) + '.json')
            cached[row['row_id']] = json.loads(path.read_text())
    for setting in settings:
        evaluate(setting, cached)
