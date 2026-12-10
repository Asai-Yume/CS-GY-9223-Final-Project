"""Compare example selection with fixed LR; no network or new labeling calls.

Samplers receive only texts' embeddings and an observed-label callback. The new
official-test pool is used exclusively for reference evaluation after fitting.
"""
import sys
sys.path.insert(0, '/private/tmp/de-pilot-ml')
from collections import Counter
import csv
import hashlib
import json
import math
import time
import warnings

import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

import deepseek_smoke as s
from diagnose_lr import load, passes
from proxy_pilot import interval, metrics
from curation_prepare import DEST, EVAL, canonical, title_of

SEEDS = [11, 23, 37, 53, 71]
BUDGETS = [100, 200, 500, 1000]
METHODS = ['random', 'nearest_neighbor', 'cluster_bandit', 'query_guided',
           'ai_curated_then_random', 'ai_curated_then_nn']


def trajectory(X, query, seed, method, clusters, query_scores, curated, budget=1000):
    """No unobserved labels, source classes, or evaluation data are available here."""
    rng = np.random.default_rng(seed)
    permutation = rng.permutation(len(X))
    initial = curated.copy() if method.startswith('ai_curated') else permutation[:100]
    selected = initial.tolist()
    known = np.zeros(len(X), dtype=bool)
    known[initial] = True
    observed = query(initial)
    positives = int(observed.sum())
    is_nn = method in ('nearest_neighbor', 'ai_curated_then_nn')
    anchors = initial[observed == 1] if is_nn else np.array([], dtype=int)
    best_positive = np.full(len(X), -np.inf) if is_nn else None
    if is_nn and len(anchors):
        best_positive = np.max(X @ X[anchors].T, axis=1)
    # This diversity penalty uses texts only, including negative examples.
    redundancy = np.max(X @ X[initial].T, axis=1) if method == 'query_guided' else None
    alpha, beta = np.ones(50), np.ones(50)
    if method == 'cluster_bandit':
        for i, y in zip(initial, observed):
            alpha[clusters[i]] += y
            beta[clusters[i]] += 1-y
    trace = [{'budget': 100, 'positives': positives, 'selection_seconds': 0.0}]
    started = time.perf_counter()
    while len(selected) < budget:
        available = np.flatnonzero(~known)
        if method in ('random', 'ai_curated_then_random'):
            # Fixed uniform permutation makes the original random baseline reproducible.
            batch = permutation[~known[permutation]][:10]
        elif method in ('nearest_neighbor', 'ai_curated_then_nn'):
            if not len(anchors):
                batch = rng.choice(available, 10, replace=False)
            else:
                global_rows = rng.choice(available, 2, replace=False)
                score = best_positive.copy()
                score[known] = -np.inf; score[global_rows] = -np.inf
                batch = np.r_[global_rows, np.argsort(-score, kind='stable')[:8]]
        elif method == 'cluster_bandit':
            batch = rng.choice(available, 2, replace=False).tolist()
            allowed = ~known.copy()
            allowed[batch] = False
            for _ in range(8):
                available_clusters = np.bincount(clusters[allowed], minlength=50) > 0
                values = rng.beta(alpha, beta)
                values[~available_clusters] = -np.inf
                k = int(np.argmax(values))
                row = int(rng.choice(np.flatnonzero(allowed & (clusters == k))))
                batch.append(row); allowed[row] = False
            batch = np.array(batch)
        elif method == 'query_guided':
            batch = rng.choice(available, 2, replace=False).tolist()
            blocked = known.copy(); blocked[batch] = True
            local_redundancy = np.maximum(redundancy, np.max(X @ X[batch].T, axis=1))
            for source in [0]*4 + [1]*4:
                score = query_scores[:,source] - .15*local_redundancy
                score[blocked] = -np.inf
                row = int(np.argmax(score))
                batch.append(row); blocked[row] = True
                local_redundancy = np.maximum(local_redundancy, X @ X[row])
            batch = np.array(batch)
            redundancy = local_redundancy
        else:
            raise ValueError(method)
        assert len(batch) == 10 and len(set(batch)) == 10 and not known[batch].any()
        labels = query(batch)
        known[batch] = True; selected.extend(batch.tolist())
        new_anchors = batch[labels == 1]
        if is_nn and len(new_anchors):
            best_positive = np.maximum(best_positive, np.max(X @ X[new_anchors].T, axis=1))
            anchors = np.r_[anchors, new_anchors]
        if method == 'cluster_bandit':
            for i, y in zip(batch, labels):
                alpha[clusters[i]] += y
                beta[clusters[i]] += 1-y
        positives += int(labels.sum())
        trace.append({'budget': len(selected), 'positives': positives,
                      'selection_seconds': time.perf_counter()-started})
    return np.array(selected), trace


def audit_output(prediction, selected, oracle, reference, costs, seed, budget):
    """Same five-look, two-stratum audit; retain provenance and exact paid-row mask."""
    known = np.zeros(len(prediction), dtype=bool); known[selected] = True
    plus = np.flatnonzero((~known) & (prediction == 1))
    minus = np.flatnonzero((~known) & (prediction == 0))
    plus = np.random.default_rng(np.random.SeedSequence([seed,budget,0])).permutation(plus)
    minus = np.random.default_rng(np.random.SeedSequence([seed,budget,1])).permutation(minus)
    K = int(oracle[selected].sum())
    looks = []; accepted = False
    for fraction in [.05, .2, .5, .8, 1.]:
        p = plus[:math.ceil(len(plus)*fraction)]
        m = minus[:math.ceil(len(minus)*fraction)]
        known[p] = True; known[m] = True
        low, _ = interval(len(plus), len(p), int(oracle[p].sum()))
        _, high = interval(len(minus), len(m), int(oracle[m].sum()))
        plb = (K+low)/(K+len(plus)) if K+len(plus) else 0
        rlb = (K+low)/(K+low+high) if K+low+high else 0
        looks.append({'fraction': fraction, 'precision_lower': plb, 'recall_lower': rlb,
                      'unique_labels': int(known.sum())})
        if plb >= .9 and rlb >= .9:
            accepted = True
            break
    audit_labels = int(known.sum())-len(selected)
    fallback_labels = 0 if accepted else int((~known).sum())
    output = prediction.copy()
    if not accepted:
        known[:] = True
    output[known] = oracle[known]
    paid = float(costs[known].sum())
    return {'audit_pass': accepted, 'fallback': not accepted, 'looks': looks,
            'training_labels': len(selected), 'audit_labels': audit_labels,
            'fallback_remaining_labels': fallback_labels,
            'unique_oracle_labels': int(known.sum()),
            'proxy_decisions_retained': int((~known).sum()),
            'logical_api_cost_cny': paid, 'api_margin_cny': float(costs.sum())-paid,
            'api_savings_fraction': 1-paid/float(costs.sum()),
            'final_reference_metrics': metrics(output, reference)}, output, known


def train_and_evaluate(X, selected, oracle, reference, costs, test_X, test_y, method, seed, budget):
    record = {'method': method, 'seed': seed, 'budget': budget, 'C': 10, 'threshold': .5,
              'training_oracle_positives': int(oracle[selected].sum()),
              'training_reference_positives': int(reference[selected].sum()),
              'one_class': np.unique(oracle[selected]).size < 2}
    if record['one_class']:
        record.update({'test_metrics': None, 'test_average_precision': None,
                       'pre_query_reference_metrics': None, 'fit_inference_seconds': 0.0,
                       'convergence_warning': False,
                       'audit': {'audit_pass': False, 'fallback': True, 'looks': [],
                       'training_labels': budget, 'audit_labels': 0,
                       'fallback_remaining_labels': len(X)-budget,
                       'unique_oracle_labels': len(X), 'proxy_decisions_retained': 0,
                       'logical_api_cost_cny': float(costs.sum()), 'api_margin_cny': 0.0,
                       'api_savings_fraction': 0.0, 'final_reference_metrics': metrics(oracle, reference)}})
        return record, oracle.copy(), np.ones(len(X), dtype=bool), None
    started = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always', ConvergenceWarning)
        model = LogisticRegression(C=10, class_weight='balanced', solver='lbfgs', max_iter=1000)
        model.fit(X[selected], oracle[selected])
    score = model.predict_proba(X)[:,1]
    deployment_seconds = time.perf_counter()-started
    test_started = time.perf_counter()
    test_score = model.predict_proba(test_X)[:,1]
    test_seconds = time.perf_counter()-test_started
    pred = (score >= .5).astype(int)
    # Query output includes paid answers. Test metrics below do not include any training answer.
    pred[selected] = oracle[selected]
    record.update({'test_metrics': metrics((test_score >= .5).astype(int), test_y),
                   'test_average_precision': float(average_precision_score(test_y, test_score)),
                   'pre_query_reference_metrics': metrics(pred, reference),
                   'fit_inference_seconds': time.perf_counter()-started,
                   'training_and_dev_inference_seconds': deployment_seconds,
                   'research_test_inference_seconds': test_seconds,
                   'convergence_warning': any(issubclass(w.category, ConvergenceWarning) for w in caught)})
    started = time.perf_counter()
    result, output, known = audit_output(pred, selected, oracle, reference, costs, seed, budget)
    record['audit'] = result
    record['audit_cpu_seconds'] = time.perf_counter()-started
    return record, output, known, test_score


def main():
    assert (DEST/'ai-curator-choices.json').exists()
    rows, reference_records, X, oracle, reference, costs = load()
    test_rows = s.jsonl(EVAL/'inputs.jsonl')
    test_labels = {r['row_id']:r['reference_label'] for r in s.jsonl(EVAL/'reference-labels.jsonl')}
    test_y = np.array([test_labels[r['row_id']] for r in test_rows])
    test_X = np.load(EVAL/'embeddings.npy')
    assert test_X.shape == (20000, 384) and int(test_y.sum()) == 200
    assert {canonical(r['text']) for r in rows}.isdisjoint(canonical(r['text']) for r in test_rows)
    assert {title_of(r['text']) for r in rows}.isdisjoint(title_of(r['text']) for r in test_rows)
    assert s.digest(test_rows) == json.loads((EVAL/'embedding-config.json').read_text())['inputs_sha256']
    assert np.allclose(np.linalg.norm(test_X,axis=1), 1, atol=1e-5)
    choices = json.loads((DEST/'ai-curator-choices.json').read_text())
    mapping = json.loads((DEST/'curator-map.json').read_text())
    indices = {r['row_id']:i for i,r in enumerate(rows)}
    curated = np.array([indices[mapping[r['candidate_id']]] for r in choices['choices']])
    assert len(set(curated)) == len(curated) == 100
    own_labels = np.array([r['curator_label'] for r in choices['choices']])
    s.save(DEST/'curator-label-check.json', {'selected': 100,
           'oracle_positives': int(oracle[curated].sum()), 'reference_positives': int(reference[curated].sum()),
           'ai_oracle_disagreements': [{'candidate_id':c['candidate_id'], 'ai':int(y),
             'oracle':int(oracle[i]), 'reference':int(reference[i])}
             for c,y,i in zip(choices['choices'],own_labels,curated) if y != oracle[i]],
           'ai_reference_disagreements': int((own_labels != reference[curated]).sum())})
    arrays = {}; records = []; traces = []; validation = []
    with threadpool_limits(limits=1):
        started = time.perf_counter()
        clustering = MiniBatchKMeans(n_clusters=50, random_state=20261208, n_init=3, batch_size=1024)
        clusters = clustering.fit_predict(X)
        cluster_seconds = time.perf_counter()-started
        np.save(DEST/'cluster-assignments.npy', clusters)
        query_started = time.perf_counter()
        Q = np.load(DEST/'query-embeddings.npy')
        similarities = X @ Q.T
        query_scores = np.c_[similarities[:,:4].max(axis=1), similarities[:,4:].max(axis=1)]
        query_scoring_seconds = time.perf_counter()-query_started
        for method in METHODS:
            for seed in SEEDS:
                revealed = np.zeros(len(X), dtype=bool)
                def query(selected):
                    assert not revealed[selected].any()
                    revealed[selected] = True
                    return oracle[selected].copy()
                started = time.perf_counter()
                selected, trace = trajectory(X, query, seed, method, clusters, query_scores, curated)
                sampler_seconds = time.perf_counter()-started
                assert revealed.sum() == 1000 and len(set(selected)) == 1000
                if not method.startswith('ai_curated'):
                    assert np.array_equal(selected[:100], np.random.default_rng(seed).permutation(len(X))[:100])
                # Alter every never-requested label; choices must be unchanged.
                counterfactual = oracle.copy(); counterfactual[~revealed] = 1-counterfactual[~revealed]
                replay, _ = trajectory(X, lambda ids:counterfactual[ids].copy(), seed, method,
                                       clusters, query_scores, curated)
                assert np.array_equal(selected, replay)
                validation.append({'method':method, 'seed':seed, 'unique_queries':1000,
                                   'unobserved_label_perturbation_invariant':True})
                traces.append({'method':method, 'seed':seed, 'trace':trace,
                               'selected_row_ids':[rows[i]['row_id'] for i in selected],
                               'sampler_seconds_to_1000':sampler_seconds})
                for budget in BUDGETS:
                    train = selected[:budget]
                    record, output, known, test_score = train_and_evaluate(
                        X, train, oracle, reference, costs, test_X, test_y, method, seed, budget)
                    record['training_source_classes'] = dict(Counter(reference_records[rows[i]['row_id']]['source_class'] for i in train))
                    # Source classes are evaluator-only; never supplied to trajectory().
                    record['sampler_seconds_to_1000'] = sampler_seconds
                    record['training_api_cost_cny'] = float(costs[train].sum())
                    key = f'{method}_{seed}_{budget}'
                    arrays[key+'_train'] = train
                    arrays[key+'_known'] = np.packbits(known)
                    arrays[key+'_final'] = np.packbits(output.astype(bool))
                    if test_score is not None:
                        arrays[key+'_test_scores'] = test_score.astype(np.float32)
                    records.append(record)
                print('Finished', method, 'seed', seed, flush=True)
        # Own AI labels versus shared oracle labels on exactly the same curated100 texts.
        model = LogisticRegression(C=10, class_weight='balanced', solver='lbfgs', max_iter=1000)
        model.fit(X[curated], own_labels)
        ai_score = model.predict_proba(test_X)[:,1]
        s.save(DEST/'ai-label-ablation.json', {'budget':100, 'curated_texts_identical':True,
               'test_metrics':metrics((ai_score>=.5).astype(int), test_y),
               'test_average_precision':float(average_precision_score(test_y,ai_score)),
               'interpretation':'Label-source diagnostic only; AI curation/inference is unpriced and not a cost baseline.'})
    s.save(DEST/'results.json', {'created_at_utc':s.now(), 'records':records,
           'cluster_preprocessing_seconds':cluster_seconds, 'new_api_calls':0,
           'query_scoring_preprocessing_seconds':query_scoring_seconds,
           'evaluation_scope':'First frozen-protocol, official-test reference comparison. No test-query oracle scan or certification.',
           'cost_scope':'Historical development-pool logical API cost. Local compute and AI curator overhead unpriced.'})
    s.save(DEST/'trajectories.json', traces)
    np.savez_compressed(DEST/'row-level-results.npz', **arrays)
    s.save(DEST/'validation.json', {'evaluation_rows':20000, 'evaluation_positives':200,
           'train_test_normalized_text_and_title_overlap':0, 'embedding_alignment':'passed',
           'convergence_warnings':sum(r['convergence_warning'] for r in records),
           'checks':validation, 'methods':len(METHODS), 'fits_attempted':len(records),
           'curation_sha256':hashlib.sha256((DEST/'ai-curator-choices.json').read_bytes()).hexdigest(),
           'plan_sha256':hashlib.sha256((DEST/'plan.json').read_bytes()).hexdigest()})
    summaries = []
    for method in METHODS:
        for budget in BUDGETS:
            group = [r for r in records if r['method']==method and r['budget']==budget]
            trained = [r for r in group if not r['one_class']]
            summary = {'method':method, 'budget':budget, 'trainable':len(trained),
                       'positive_min':min(r['training_oracle_positives'] for r in group),
                       'positive_max':max(r['training_oracle_positives'] for r in group),
                       'test_joint_target_passes':sum(passes(r['test_metrics']) for r in trained),
                       'dev_query_joint_target_passes':sum(passes(r['pre_query_reference_metrics']) for r in trained),
                       'dev_audit_passes':sum(r['audit']['audit_pass'] for r in group),
                       'dev_mean_unique_labels':np.mean([r['audit']['unique_oracle_labels'] for r in group]),
                       'dev_mean_api_cost_cny':np.mean([r['audit']['logical_api_cost_cny'] for r in group]),
                       'dev_mean_api_savings_fraction':np.mean([r['audit']['api_savings_fraction'] for r in group])}
            for metric in ['precision','recall','f1']:
                values = [r['test_metrics'][metric] for r in trained if r['test_metrics'][metric] is not None]
                for stat, function in [('mean',np.mean),('min',np.min),('max',np.max)]:
                    summary[f'test_{metric}_{stat}'] = float(function(values)) if values else None
            summaries.append(summary)
    s.save(DEST/'summary.json', summaries)
    with (DEST/'summary.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(summaries[0]));writer.writeheader();writer.writerows(summaries)
    print(json.dumps([r for r in summaries if r['budget']==1000], indent=2))


if __name__ == '__main__':
    main()
