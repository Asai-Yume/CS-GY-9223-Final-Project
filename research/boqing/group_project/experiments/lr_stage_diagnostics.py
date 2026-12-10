"""Retrospective LR-only evaluation and stage attribution; read existing experiments only."""
import sys
sys.path.insert(0, '/private/tmp/de-pilot-ml')
import csv
import hashlib
import json
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

import deepseek_smoke as s
from proxy_pilot import metrics
from curation_prepare import EVAL, DEST as CURATION, canonical, title_of
from fresh_query_scan import ROOT, OUT as FRESH, SEEDS
from pilot_scan import OUT as ORIGINAL
from evaluate_scale_query import load_pool
from grid_ab import read_cache
from report_budget_grid import directories

DEST = ROOT / 'artifacts/lr-stage-diagnostics-v1'
GRID = ROOT / 'artifacts/training-budget-grid-v1'
BUDGETS = json.loads((GRID / 'plan.json').read_text())['budgets']
STAGES = ['training', 'routing', 'audit', 'fallback']
METRICS = ['tp', 'fp', 'tn', 'fn', 'precision', 'recall', 'f1', 'fpr']
SOURCES = {}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def track(path):
    name = str(path.relative_to(ROOT.parent))
    value = sha(path)
    assert name not in SOURCES or SOURCES[name] == value
    SOURCES[name] = value
    return path


def read_json(path):
    return json.loads(track(path).read_text())


def read_csv(path):
    with track(path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def save_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader(); writer.writerows(rows)


def add_metrics(row, prefix, values):
    row.update({prefix + '_' + k: (values[k] if values else None) for k in METRICS})


def evaluation():
    rows = s.jsonl(track(EVAL / 'inputs.jsonl'))
    labels = {r['row_id']: r['reference_label'] for r in s.jsonl(track(EVAL / 'reference-labels.jsonl'))}
    X = np.load(track(EVAL / 'embeddings.npy'))
    y = np.array([labels[r['row_id']] for r in rows])
    cfg = read_json(EVAL / 'embedding-config.json')
    assert X.shape == (20000, 384) and y.sum() == 200 and s.digest(rows) == cfg['inputs_sha256']
    return rows, X, y


def isolated(data, evrows, directory):
    rows = data[0]
    assert {r['row_id'] for r in rows}.isdisjoint(r['row_id'] for r in evrows)
    assert {canonical(r['text']) for r in rows}.isdisjoint(canonical(r['text']) for r in evrows)
    assert {title_of(r['text']) for r in rows}.isdisjoint(title_of(r['text']) for r in evrows)
    for name in ['inputs.jsonl', 'reference-labels.jsonl', 'embeddings.npy', 'embedding-config.json']:
        track(directory / name)
    cfg = read_json(directory / 'embedding-config.json')
    assert cfg['revision'] == read_json(EVAL / 'embedding-config.json')['revision']


def fit_diagnostic(data, test, train, C, metadata, saved_score=None, saved_test=None):
    rows, X, oracle, reference, costs = data
    _, test_X, test_y = test
    train = np.asarray(train)
    unknown = np.ones(len(rows), bool); unknown[train] = False
    assert len(set(train.tolist())) == len(train)
    one_class = np.unique(oracle[train]).size < 2
    rec = {**metadata, 'training_budget': len(train), 'C': C, 'one_class': one_class,
           'training_positives': int(oracle[train].sum()), 'untrained_rows': int(unknown.sum()),
           'untrained_reference_positives': int(reference[unknown].sum()),
           'heldout_n': len(test_y), 'heldout_positives': int(test_y.sum()),
           'LR_decision_threshold': .5, 'routing_threshold': .03,
           'saved_pool_scores_reproduced': None, 'max_score_difference': None,
           'heldout_routed_fraction_at_003': None, 'heldout_auto_no_false_negatives_at_003': None,
           'convergence_warning': False}
    evidence = {'train': train}
    score = None
    if not one_class:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always', ConvergenceWarning)
            model = LogisticRegression(C=C, class_weight='balanced', solver='lbfgs', max_iter=1000)
            model.fit(X[train], oracle[train])
        score = model.predict_proba(X)[:, 1]
        test_score = model.predict_proba(test_X)[:, 1]
        if saved_score is not None:
            delta = float(np.max(np.abs(score - saved_score)))
            assert delta < 1e-9, (metadata, delta)
            assert np.array_equal(score >= .5, saved_score >= .5)
            assert np.array_equal(score >= .03, saved_score >= .03)
            rec.update(saved_pool_scores_reproduced=True, max_score_difference=delta)
            score = saved_score
        if saved_test is not None:
            assert np.allclose(test_score, saved_test, atol=1e-7)
            assert np.array_equal(test_score >= .5, saved_test >= .5)
        rec['convergence_warning'] = any(issubclass(x.category, ConvergenceWarning) for x in caught)
        rec['heldout_routed_fraction_at_003'] = float(np.mean(test_score >= .03))
        rec['heldout_auto_no_false_negatives_at_003'] = int(((test_score < .03) & (test_y == 1)).sum())
        add_metrics(rec, 'heldout_lr', metrics((test_score >= .5).astype(int), test_y))
        add_metrics(rec, 'untrained_lr', metrics((score[unknown] >= .5).astype(int), reference[unknown]))
        evidence.update(coef=model.coef_, intercept=model.intercept_,
                        heldout_predictions=np.packbits(test_score >= .5))
    else:
        assert saved_score is None and saved_test is None
        add_metrics(rec, 'heldout_lr', None); add_metrics(rec, 'untrained_lr', None)
    return rec, evidence, score


def vector_metrics(pred, reference):
    pred = np.asarray(pred, bool)
    pos = reference.astype(bool)
    tp = (pred & pos).sum(axis=1); fp = (pred & ~pos).sum(axis=1)
    fn = (~pred & pos).sum(axis=1); tn = (~pred & ~pos).sum(axis=1)
    out = []
    for a, b, c, d in zip(tp, fp, fn, tn):
        a, b, c, d = map(int, [a, b, c, d])
        ratio = lambda x, y: x / y if y else None
        out.append(dict(tp=a, fp=b, tn=d, fn=c, precision=ratio(a, a+b),
                        recall=ratio(a, a+c), f1=ratio(2*a, 2*a+b+c), fpr=ratio(b, b+d)))
    return out


def analyze_directory(data, test, directory, metadata, methods=None):
    source_models = np.load(track(directory / 'model-scores-and-training.npz'))
    model_rows = read_csv(directory / 'trained-models.csv')
    policies = read_csv(directory / 'policy-runs.csv')
    with np.load(track(directory / 'policy-masks.npz')) as masks:
        packed_output = masks['output']
    rows, X, oracle, gold, costs = data
    model_results = []; policy_results = []; evidence = {}
    for m in model_rows:
        method, seed = m['method'], int(m['seed'])
        if methods and method not in methods:
            continue
        key = f'{method}_{seed}'
        selected = source_models[key + '_train']
        saved_score = source_models[key + '_score'] if key + '_score' in source_models else None
        meta = {**metadata, 'method': method, 'seed': seed,
                'result_directory': str(directory.relative_to(ROOT))}
        rec, ev, score = fit_diagnostic(data, test, selected, 10, meta, saved_score)
        evidence.update({key + '_' + k: v for k, v in ev.items()})
        unknown = np.ones(len(rows), bool); unknown[selected] = False
        routed = unknown & (score >= .03) if score is not None else np.zeros(len(rows), bool)
        pre = np.zeros(len(rows), int); pre[~unknown | routed] = oracle[~unknown | routed]
        raw = (score >= .5).astype(int) if score is not None else None
        before = metrics(pre, gold) if score is not None else None
        add_metrics(rec, 'untrained_after_routing', metrics(pre[unknown], gold[unknown]) if score is not None else None)
        rec['routing_fixed_errors'] = int(((raw != gold) & (pre == gold) & unknown).sum()) if raw is not None else None
        rec['routing_introduced_errors'] = int(((raw == gold) & (pre != gold) & unknown).sum()) if raw is not None else None
        rec['initial_auto_no_reference_positives'] = int(gold[unknown & ~routed].sum()) if score is not None else None
        rec['initial_auto_no_oracle_positives'] = int(oracle[unknown & ~routed].sum()) if score is not None else None
        rec['initial_auto_no_rows'] = int((unknown & ~routed).sum()) if score is not None else None
        model_results.append(rec)
        rs = [r for r in policies if r['method'] == method and int(r['model_seed']) == seed
              and r['execution'] == 'score_routing' and r['audit_group'] == 'primary_repeated']
        assert len(rs) == 20
        outputs = np.unpackbits(packed_output[[int(r['run_id']) for r in rs]], axis=1)[:, :len(rows)].astype(bool)
        final_all = vector_metrics(outputs, gold)
        final_untrained = vector_metrics(outputs[:, unknown], gold[unknown])
        for i, old in enumerate(rs):
            row = {**meta, 'training_budget': len(selected), 'audit_replicate': int(old['audit_replicate']),
                   'one_class': rec['one_class'], 'census': int(old['unique_oracle_labels']) == len(rows),
                   'fallback': old['fallback'] == 'True', 'full_scan_api_cost_cny': float(costs.sum()),
                   'api_cost_cny': float(old['api_cost_cny']), 'api_savings_fraction': float(old['api_savings_fraction']),
                   'oracle_coverage_fraction': int(old['unique_oracle_labels']) / len(rows),
                   'differences_from_full_oracle': int((outputs[i] != oracle).sum()),
                   'audit_fixed_errors': None, 'audit_introduced_errors': None,
                   'routing_fixed_errors': rec['routing_fixed_errors'],
                   'routing_introduced_errors': rec['routing_introduced_errors']}
            for k in METRICS:
                actual = final_all[i][k]
                expected = float(old['final_reference_' + k]) if old['final_reference_' + k] else None
                assert actual == expected, (meta, k)
                if before is not None:
                    assert before[k] == (float(old['pre_reference_' + k]) if old['pre_reference_' + k] else None)
            add_metrics(row, 'final_all', final_all[i]); add_metrics(row, 'final_untrained', final_untrained[i])
            if score is not None:
                row['audit_fixed_errors'] = int(((pre != gold) & (outputs[i] == gold) & unknown).sum())
                row['audit_introduced_errors'] = int(((pre == gold) & (outputs[i] != gold) & unknown).sum())
                assert (rec['untrained_lr_fp'] + rec['untrained_lr_fn'] - rec['routing_fixed_errors']
                        + rec['routing_introduced_errors'] - row['audit_fixed_errors'] + row['audit_introduced_errors']
                        == final_untrained[i]['fp'] + final_untrained[i]['fn'])
            for stage in STAGES:
                row[stage + '_cost_cny'] = float(old[stage + '_cost_cny'])
                row[stage + '_labels'] = int(old[stage + '_labels'])
            assert abs(sum(row[x + '_cost_cny'] for x in STAGES) - row['api_cost_cny']) < 1e-10
            assert sum(row[x + '_labels'] for x in STAGES) == int(old['unique_oracle_labels'])
            policy_results.append(row)
    source_models.close()
    return model_results, policy_results, evidence


def source_check():
    manifest = json.loads((ROOT.parent / 'windows-qwen-handoff/MANIFEST.json').read_text())['files']
    for name, value in SOURCES.items():
        assert sha(ROOT.parent / name) == value
        assert name in manifest and manifest[name]['sha256'] == value, name
    s.save(DEST / 'source-hashes.json', SOURCES)


def dense_and_fresh(test):
    cache = read_cache()
    settings = read_json(GRID / 'settings.json')
    for setting in settings:
        directory = ROOT / setting['data_directory']
        data = load_pool(directory, cache)
        isolated(data, test[0], directory)
        out = DEST / setting['key']; out.mkdir(parents=True, exist_ok=True)
        for budget in BUDGETS:
            target = out / f'budget-{budget:04d}'
            if target.with_suffix('.json').exists():
                continue
            models = []; runs = []; arrays = {}
            for results_dir in directories(setting, budget):
                meta = {'study': 'dense_grid', 'setting': setting['key'], 'n': setting['n'],
                        'prevalence': setting['prevalence']}
                m, r, ev = analyze_directory(data, test, results_dir, meta)
                models += m; runs += r; arrays.update(ev)
            assert len(models) == 15 and len(runs) == 300
            np.savez_compressed(target.with_suffix('.npz'), **arrays)
            save_csv(target.with_name(target.name + '-models.csv'), models)
            save_csv(target.with_name(target.name + '-stages.csv'), runs)
            s.save(target.with_suffix('.json'), {'models': len(models), 'audit_runs': len(runs), 'new_API_calls': 0})
        source_check()
        print(json.dumps({'completed': setting['key'], 'budgets': len(BUDGETS), 'model_attempts': 285}), flush=True)
    del cache
    out = DEST / 'fresh-10k'; out.mkdir(exist_ok=True)
    if not (out / 'complete.json').exists():
        import fresh_query_evaluate as fresh
        data = fresh.load(); isolated(data, test[0], FRESH)
        meta = {'study': 'fresh_query', 'setting': 'fresh-10k', 'n': 10000, 'prevalence': .01}
        models, runs, arrays = analyze_directory(data, test, FRESH, meta)
        save_csv(out / 'models.csv', models); save_csv(out / 'stages.csv', runs)
        np.savez_compressed(out / 'models.npz', **arrays)
        s.save(out / 'complete.json', {'models': len(models), 'audit_runs': len(runs), 'new_API_calls': 0})


def historical(test):
    import diagnose_lr
    old_rows, _, X, oracle, gold, costs = diagnose_lr.load()
    data = old_rows, X, oracle, gold, costs
    isolated(data, test[0], ORIGINAL)
    records = []; saved = {}; id_to_i = {r['row_id']: i for i, r in enumerate(old_rows)}
    curation = read_json(CURATION / 'results.json')['records']
    arrays = np.load(track(CURATION / 'row-level-results.npz'))
    fit_cache = {}

    def analyze(train, C, meta, old, old_pre, audit, saved_test=None):
        token = (float(C), tuple(train))
        if token not in fit_cache:
            fit_cache[token] = fit_diagnostic(data, test, train, C, meta, saved_test=saved_test)
        base_rec, evidence, score = fit_cache[token]
        rec = {**base_rec, **meta}
        key = f"{meta['study']}_{meta['method']}_{meta['seed']}_{len(train)}_C{C}"
        saved.update({key + '_' + k: v for k, v in evidence.items()})
        if score is not None:
            pre = (score >= .5).astype(int); pre[train] = oracle[train]
            assert metrics(pre, gold) == old_pre
        rec.update({'historical_api_savings_fraction': audit['api_savings_fraction'],
                    'historical_api_cost_cny': audit['logical_api_cost_cny'],
                    'historical_census': audit['unique_oracle_labels'] == len(old_rows),
                    'historical_cost_origin': ('one_class_full_fallback_under_original_protocol'
                        if meta['study'] == 'early_lr_diagnostics' and rec['one_class'] else 'stored_historical_ledger')})
        add_metrics(rec, 'historical_final', audit['final_reference_metrics'])
        add_metrics(rec, 'historical_pre_all', old_pre)
        records.append(rec)

    for old in read_json(ORIGINAL / 'random-lr-results.json')['policies']:
        train = np.array([id_to_i[x] for x in old['trained_row_ids']])
        meta = {'study': 'initial_pilot', 'setting': 'original-10k', 'n': 10000, 'prevalence': .01,
                'method': 'random', 'seed': old['seed']}
        analyze(train, 1, meta, old, old['pre_audit_reference_metrics'], old)
    for old in curation:
        key = f"{old['method']}_{old['seed']}_{old['budget']}"
        meta = {'study': 'curation', 'setting': 'original-10k', 'n': 10000, 'prevalence': .01,
                'method': old['method'], 'seed': old['seed']}
        test_score = arrays[key + '_test_scores'] if key + '_test_scores' in arrays else None
        analyze(arrays[key + '_train'], 10, meta, old, old['pre_query_reference_metrics'], old['audit'], test_score)
        if old['test_metrics'] is not None:
            assert all(records[-1]['heldout_lr_' + k] == old['test_metrics'][k] for k in METRICS)
    # Include the earlier C / selection diagnostics, not only the later chosen C=10.
    nn_train = {seed: arrays[f'nearest_neighbor_{seed}_1000_train'] for seed in SEEDS}
    for name in ['grid-results.json', 'nn-results.json']:
        for old in read_json(ORIGINAL / 'lr-diagnosis-2026-12-08' / name)['records']:
            method, seed, budget = old['sampler'], old['seed'], old['budget']
            train = (np.random.default_rng(seed).permutation(len(old_rows)) if method == 'random' else nn_train[seed])[:budget]
            audit = old.get('audit')
            if audit is None:
                assert old['one_class']
                audit = {'api_savings_fraction': 0., 'logical_api_cost_cny': float(costs.sum()),
                         'unique_oracle_labels': len(old_rows), 'final_reference_metrics': metrics(oracle, gold)}
            meta = {'study': 'early_lr_diagnostics', 'setting': 'original-10k', 'n': 10000, 'prevalence': .01,
                    'method': method, 'seed': seed}
            analyze(train, old['C'], meta, old, old.get('pre_reference_metrics'), audit)
    arrays.close()
    save_csv(DEST / 'historical-models.csv', records)
    np.savez_compressed(DEST / 'historical-model-evidence.npz', **saved)

    threshold_dir = ORIGINAL / 'confidence-routing-2026-12-08/threshold-grid-0005'
    threshold_summary = read_json(threshold_dir / 'summary.json')
    nn = [r for r in records if r['study'] == 'curation' and r['method'] == 'nearest_neighbor' and r['training_budget'] == 1000]
    assert len(nn) == 5 and not any(r['one_class'] for r in nn)
    rows = []
    for old in threshold_summary:
        row = dict(old)
        for metric in ['precision', 'recall', 'f1']:
            row['fixed_heldout_lr_' + metric] = float(np.mean([r['heldout_lr_' + metric] for r in nn]))
        rows.append(row)
    save_csv(DEST / 'historical-threshold-comparison.csv', rows)
    print(json.dumps({'historical_model_records': len(records), 'thresholds': len(rows),
                      'historical_unique_model_specs': len(fit_cache)}), flush=True)


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    if (DEST / 'source-hashes.json').exists():
        SOURCES.update(json.loads((DEST / 'source-hashes.json').read_text()))
    plan = {'created_at_utc': s.now(), 'scope': 'Retrospective diagnostic, not new independent confirmation',
            'fixed_heldout': str(EVAL.relative_to(ROOT)), 'heldout_rows': 20000, 'heldout_positives': 200,
            'heldout_prevalence': .01, 'heldout_prior_use': 'Previously used in curation/selection; development evaluation now',
            'test_labels_never_used_for_fit': True, 'standalone_threshold': .5, 'routing_threshold_unchanged': .03,
            'stage_population': 'Same non-training query rows per model across raw LR, post-routing, final; population varies across models/budgets',
            'cost_population': 'Whole original query pool; original row-unique historical API ledger; local compute unpriced',
            'missing_models': 'One-class is N/A, not zero quality; mean quality among fitted models with denominators',
            'refits': 'Exact old training IDs/DeepSeek labels/hyperparameters; compare all existing saved pool scores',
            'mutate_old_experiments': False, 'new_API_calls': 0, 'new_data': False}
    if not (DEST / 'plan.json').exists():
        s.save(DEST / 'plan.json', plan)
    test = evaluation()
    with threadpool_limits(limits=1):
        dense_and_fresh(test)
        historical(test)
    source_check()
    s.save(DEST / 'complete.json', {'completed_at_utc': s.now(), 'source_files_unchanged': len(SOURCES), 'new_API_calls': 0})
    print('Completed LR-only, paired-stage, historical diagnostics; no API calls.', flush=True)


if __name__ == '__main__':
    main()
