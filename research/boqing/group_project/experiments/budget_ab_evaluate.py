"""Budget2000 evaluator derived from frozen fresh_query_evaluate; all other policies fixed."""
import sys
sys.path.insert(0, '/private/tmp/de-pilot-ml')
import json
import math
import time
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

import deepseek_smoke as s
from confidence_routing import save_csv
from curation_study import trajectory, audit_output
from fresh_query_scan import OUT, SEEDS, THRESHOLD
from proxy_pilot import metrics
from diagnose_lr import passes

TRAINING_BUDGET = 2000
AUDIT_RNG_SALT = 1000  # Preserve the original audit random stream in this paired A/B.
STAGES = ['training', 'routing', 'audit', 'fallback']


def load():
    rows = s.jsonl(OUT / 'inputs.jsonl')
    references = {r['row_id']: r['reference_label'] for r in s.jsonl(OUT / 'reference-labels.jsonl')}
    records = [json.loads(p.read_text()) for p in (OUT / 'cache').glob('*.json')]
    cached = {r['row_id']: r for r in records}
    assert len(records) == len(cached) == len(rows) == 10000
    assert len({r['response']['id'] for r in records}) == 10000
    for row in rows:
        r = cached[row['row_id']]
        assert r['request_hash'] == s.digest(s.request_for(row)) and r['content_hash'] == row['content_hash']
        assert s.inspect_response(r['response'])['prediction'] == r['prediction']
    oracle = np.array([cached[r['row_id']]['prediction'] for r in rows])
    reference = np.array([references[r['row_id']] for r in rows])
    costs = np.array([cached[r['row_id']]['cost_cny'] for r in rows])
    X = np.load(OUT / 'embeddings.npy')
    assert X.shape == (10000, 384) and np.isfinite(X).all()
    assert np.allclose(np.linalg.norm(X, axis=1), 1, atol=1e-5)
    assert s.digest(rows) == json.loads((OUT / 'embedding-config.json').read_text())['inputs_sha256']
    return rows, X, oracle, reference, costs


def main():
    assert OUT.parent.name == 'results' and OUT.parent.parent.name == 'training-budget-ab-v1'
    rows, X, oracle, reference, costs = load()
    plan = json.loads((OUT / 'plan.json').read_text())
    assert plan['candidate']['threshold'] == THRESHOLD == .03
    assert plan['training_budget'] == TRAINING_BUDGET == 2000
    records = []; models = {}; model_records = []; trajectories = []; looks = []
    masks = {name: [] for name in STAGES + ['known', 'output']}
    with threadpool_limits(limits=1):
        for method in plan['methods']:
            for seed in SEEDS:
                observed_ids = []
                def query(ids):
                    observed_ids.extend(int(i) for i in ids)
                    return oracle[ids].copy()
                started = time.perf_counter()
                train, trace = trajectory(X, query, seed, method, None, None, None, budget=TRAINING_BUDGET)
                sampler_seconds = time.perf_counter() - started
                assert len(train) == len(set(observed_ids)) == len(observed_ids) == TRAINING_BUDGET
                assert np.array_equal(train, np.array(observed_ids))
                prefix = f'{method}_{seed}'
                trajectories.append({'method': method, 'seed': seed, 'training_row_ids': [rows[i]['row_id'] for i in train], 'trace': trace})
                trained = np.zeros(len(X), bool); trained[train] = True
                one_class = np.unique(oracle[train]).size < 2
                score = None; convergence = False; fit_seconds = 0.
                if not one_class:
                    started = time.perf_counter()
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter('always', ConvergenceWarning)
                        model = LogisticRegression(C=10, class_weight='balanced', solver='lbfgs', max_iter=1000)
                        model.fit(X[train], oracle[train]); score = model.predict_proba(X)[:, 1]
                    fit_seconds = time.perf_counter() - started
                    convergence = any(issubclass(w.category, ConvergenceWarning) for w in caught)
                    assert np.isfinite(score).all()
                    models[prefix + '_score'] = score
                models[prefix + '_train'] = train
                model_records.append({'method': method, 'seed': seed, 'training_positives': int(oracle[train].sum()),
                                      'one_class': one_class, 'convergence_warning': convergence,
                                      'sampler_seconds': sampler_seconds, 'fit_and_predict_seconds': fit_seconds})
                for execution in ['direct_proxy', 'score_routing']:
                    routed = np.zeros(len(X), bool)
                    if score is not None and execution == 'score_routing':
                        routed = (~trained) & (score >= THRESHOLD)
                    initial = trained | routed
                    prediction = (score >= .5).astype(int) if score is not None and execution == 'direct_proxy' else np.zeros(len(X), int)
                    prediction[initial] = oracle[initial]
                    pre_reference = metrics(prediction, reference) if score is not None else None
                    pre_oracle = metrics(prediction, oracle) if score is not None else None
                    for replicate in [-1] + list(range(20)):
                        audit_seed = seed if replicate == -1 else 900000 + seed * 100 + replicate
                        started = time.perf_counter()
                        audited = np.zeros(len(X), bool)
                        if one_class:
                            paid = np.ones(len(X), bool); output = oracle.copy(); fallback = ~trained
                            a = {'audit_pass': False, 'fallback': True, 'looks': []}
                        else:
                            a, output, paid = audit_output(prediction, np.flatnonzero(initial), oracle, reference, costs, audit_seed, AUDIT_RNG_SALT)
                            fraction = a['looks'][-1]['fraction']
                            for stratum, value in [(0, 1), (1, 0)]:
                                candidates = np.flatnonzero((~initial) & (prediction == value))
                                order = np.random.default_rng(np.random.SeedSequence([audit_seed, AUDIT_RNG_SALT, stratum])).permutation(candidates)
                                audited[order[:math.ceil(len(order) * fraction)]] = True
                            fallback = paid & (~initial) & (~audited)
                        audit_seconds = time.perf_counter() - started
                        stage_masks = dict(zip(STAGES, [trained, routed, audited, fallback]))
                        assert np.all(sum(mask.astype(int) for mask in stage_masks.values()) <= 1)
                        assert np.array_equal(paid, trained | routed | audited | fallback)
                        assert np.array_equal(output[paid], oracle[paid])
                        assert np.array_equal(output[~paid], prediction[~paid])
                        final_reference = metrics(output, reference); final_oracle = metrics(output, oracle)
                        rec = {
                            'run_id': len(records), 'method': method, 'execution': execution, 'model_seed': seed,
                            'audit_group': 'original' if replicate == -1 else 'primary_repeated',
                            'audit_replicate': replicate, 'audit_seed': audit_seed,
                            'threshold': THRESHOLD if execution == 'score_routing' else .5,
                            'one_class': one_class, 'training_positives': int(oracle[train].sum()),
                            'audit_pass': a['audit_pass'], 'fallback': a['fallback'],
                            'stop_fraction': a['looks'][-1]['fraction'] if a['looks'] else None,
                            'unique_oracle_labels': int(paid.sum()), 'proxy_decisions_retained': int((~paid).sum()),
                            'api_cost_cny': float(costs[paid].sum()), 'api_savings_fraction': 1 - float(costs[paid].sum() / costs.sum()),
                            'reference_quality_pass': passes(final_reference), 'oracle_quality_pass': passes(final_oracle),
                            'differences_from_full_oracle': int((output != oracle).sum()),
                            'pre_skipped_oracle_positives': int(oracle[~initial].sum()) if execution == 'score_routing' and not one_class else None,
                            'sampler_seconds': sampler_seconds, 'fit_and_predict_seconds': fit_seconds,
                            'audit_local_seconds': audit_seconds, 'local_compute_cost_cny': None,
                            'convergence_warning': convergence, 'new_api_calls': 0,
                        }
                        for name, measured in [('pre_reference', pre_reference), ('pre_oracle', pre_oracle),
                                               ('final_reference', final_reference), ('final_oracle', final_oracle)]:
                            rec.update({name + '_' + k: v for k, v in (measured or {k: None for k in final_reference}).items()})
                        for name, mask in stage_masks.items():
                            rec[name + '_labels'] = int(mask.sum()); rec[name + '_cost_cny'] = float(costs[mask].sum())
                        assert abs(sum(rec[name + '_cost_cny'] for name in STAGES) - rec['api_cost_cny']) < 1e-12
                        for name, mask in {**stage_masks, 'known': paid, 'output': output.astype(bool)}.items():
                            masks[name].append(np.packbits(mask))
                        looks.append({'run_id': rec['run_id'], 'looks': a['looks']})
                        records.append(rec)
                print('Completed fixed fresh-query policies', method, seed, 'training positives', int(oracle[train].sum()), flush=True)
    save_csv(OUT / 'policy-runs.csv', records); save_csv(OUT / 'trained-models.csv', model_records)
    np.savez_compressed(OUT / 'model-scores-and-training.npz', **models)
    np.savez_compressed(OUT / 'policy-masks.npz', **{name: np.stack(values) for name, values in masks.items()})
    s.save(OUT / 'trajectories.json', trajectories)
    with (OUT / 'audit-looks.jsonl').open('w') as f:
        for item in looks:
            f.write(json.dumps(item) + '\n')
    summaries = []
    for group in ['original', 'primary_repeated']:
        for method in plan['methods']:
            for execution in ['direct_proxy', 'score_routing']:
                rs = [r for r in records if r['audit_group'] == group and r['method'] == method and r['execution'] == execution]
                rec = {'audit_group': group, 'method': method, 'execution': execution, 'runs': len(rs), 'fixed_models': 5}
                names = ['api_cost_cny', 'api_savings_fraction', 'unique_oracle_labels', 'proxy_decisions_retained',
                         'final_reference_precision', 'final_reference_recall', 'final_oracle_precision', 'final_oracle_recall',
                         'training_positives', 'sampler_seconds', 'fit_and_predict_seconds', 'audit_local_seconds']
                names += [stage + suffix for stage in STAGES for suffix in ['_labels', '_cost_cny']]
                for name in names:
                    values = [r[name] for r in rs]
                    rec['mean_' + name] = float(np.mean(values)); rec['min_' + name] = min(values); rec['max_' + name] = max(values)
                for name in ['audit_pass', 'fallback', 'reference_quality_pass', 'oracle_quality_pass', 'one_class']:
                    rec[name + '_count'] = sum(r[name] for r in rs)
                for fraction in [.05, .2, .5, .8, 1.]:
                    rec[f'stops_at_{fraction:g}'] = sum(r['stop_fraction'] == fraction for r in rs)
                rec['census_count'] = sum(r['unique_oracle_labels'] == len(X) for r in rs)
                summaries.append(rec)
    s.save(OUT / 'policy-summary.json', summaries); save_csv(OUT / 'policy-summary.csv', summaries)
    s.save(OUT / 'evaluation-meta.json', {'created_at_utc': s.now(), 'new_api_calls': 0,
           'model_fits': sum(not r['one_class'] for r in model_records), 'policy_runs': len(records),
           'primary_policy_runs': sum(r['audit_group'] == 'primary_repeated' for r in records),
           'full_oracle_reference_metrics': metrics(oracle, reference), 'full_oracle_cost_cny': float(costs.sum()),
           'no_tuning_on_confirmation': True, 'study_type': 'dependent training-budget A/B',
           'training_budget': TRAINING_BUDGET, 'audit_rng_salt': AUDIT_RNG_SALT})
    print(json.dumps([{k: r[k] for k in ['method', 'execution', 'runs', 'mean_api_cost_cny', 'mean_api_savings_fraction',
                  'mean_final_reference_precision', 'mean_final_reference_recall', 'audit_pass_count', 'census_count']}
                  for r in summaries if r['audit_group'] == 'primary_repeated'], indent=2))


if __name__ == '__main__':
    raise SystemExit('Use budget_ab.py evaluate; output directory and input pool are fixed there.')
