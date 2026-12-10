"""Independently verify fixed-evaluation predictions, denominators and unchanged sources."""
import sys
sys.path.insert(0, '/private/tmp/de-pilot-ml')
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re
import statistics

import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
DEST = ROOT / 'artifacts/lr-stage-diagnostics-v1'
EVAL = ROOT / 'artifacts/dbpedia-film-10k-p001-v1/curation-study-2026-12-08/evaluation'


def read(path):
    with path.open(encoding='utf-8-sig') as f: return list(csv.DictReader(f))


def number(x): return float(x) if x not in ['', None] else None


def assert_close(a, b):
    assert (a is None and b is None) or (a is not None and b is not None and abs(a-b) < 1e-11), (a, b)


def measured(pred, y):
    tp = int(pred[y == 1].sum()); fn = int((~pred[y == 1]).sum())
    fp = int(pred[y == 0].sum()); tn = int((~pred[y == 0]).sum())
    ratio = lambda a, b: a / b if b else None
    return dict(tp=tp, fn=fn, fp=fp, tn=tn, precision=ratio(tp, tp+fp),
                recall=ratio(tp, tp+fn), f1=ratio(2*tp, 2*tp+fp+fn), fpr=ratio(fp, fp+tn))


def main():
    with (EVAL / 'inputs.jsonl').open() as f: inputs = [json.loads(x) for x in f]
    with (EVAL / 'reference-labels.jsonl').open() as f: labels = {r['row_id']: r['reference_label'] for r in map(json.loads, f)}
    X = np.load(EVAL / 'embeddings.npy'); y = np.array([labels[r['row_id']] for r in inputs])
    assert len(y) == 20000 and y.sum() == 200
    models = read(DEST / 'model-diagnostics.csv')
    groups = defaultdict(list)
    for r in models:
        file = DEST / r['setting'] / (f"budget-{int(float(r['training_budget'])):04d}.npz" if r['study'] == 'dense_grid' else 'models.npz')
        groups[file].append(r)
    checked = unavailable = 0
    with threadpool_limits(limits=1):
        for path, rs in groups.items():
            with np.load(path) as arrays:
                for r in rs:
                    key = f"{r['method']}_{int(float(r['seed']))}"
                    train = arrays[key + '_train']
                    assert len(train) == int(float(r['training_budget'])) == len(np.unique(train))
                    if r['one_class'] == 'True':
                        assert key + '_coef' not in arrays and all(r['heldout_lr_' + m] == '' for m in ['precision', 'recall', 'f1'])
                        unavailable += 1; continue
                    coef, intercept = arrays[key + '_coef'].ravel(), float(arrays[key + '_intercept'][0])
                    pred = X @ coef + intercept >= 0  # Independent linear decision; no sklearn prediction call.
                    packed_pred = np.unpackbits(arrays[key + '_heldout_predictions'])[:len(y)].astype(bool)
                    assert np.array_equal(pred, packed_pred)
                    for name, value in measured(pred, y).items(): assert_close(value, number(r['heldout_lr_' + name]))
                    assert r['saved_pool_scores_reproduced'] == 'True' and float(r['max_score_difference']) < 1e-9
                    checked += 1
        historical = read(DEST / 'historical-models.csv')
        historical_checked = 0
        with np.load(DEST / 'historical-model-evidence.npz') as arrays:
            for r in historical:
                expected_origin = 'one_class_full_fallback_under_original_protocol' if r['study'] == 'early_lr_diagnostics' and r['one_class'] == 'True' else 'stored_historical_ledger'
                assert r['historical_cost_origin'] == expected_origin
                C = int(float(r['C'])) if r['study'] in ['curation', 'initial_pilot'] else float(r['C'])
                key = f"{r['study']}_{r['method']}_{int(float(r['seed']))}_{int(float(r['training_budget']))}_C{C}"
                if r['one_class'] == 'True':
                    assert key + '_coef' not in arrays; continue
                pred = X @ arrays[key + '_coef'].ravel() + float(arrays[key + '_intercept'][0]) >= 0
                assert np.array_equal(pred, np.unpackbits(arrays[key + '_heldout_predictions'])[:len(y)].astype(bool))
                for name, value in measured(pred, y).items(): assert_close(value, number(r['heldout_lr_' + name]))
                historical_checked += 1
    mm = defaultdict(list); pp = defaultdict(list)
    key = lambda r: (r['setting'], r['method'], float(r['training_budget']))
    for r in models: mm[key(r)].append(r)
    policies = read(DEST / 'policy-stage-diagnostics.csv')
    by_model = {(r['setting'], r['method'], float(r['training_budget']), float(r['seed'])): r for r in models}
    for r in policies:
        pp[key(r)].append(r)
        total = sum(float(r[s + '_cost_cny']) for s in ['training', 'routing', 'audit', 'fallback'])
        assert_close(total, float(r['api_cost_cny']))
        assert_close(1-total/float(r['full_scan_api_cost_cny']), float(r['api_savings_fraction']))
        m = by_model[r['setting'], r['method'], float(r['training_budget']), float(r['seed'])]
        if not r['one_class'] == 'True':
            raw_errors = float(m['untrained_lr_fp']) + float(m['untrained_lr_fn'])
            changes = -float(r['routing_fixed_errors']) + float(r['routing_introduced_errors']) - float(r['audit_fixed_errors']) + float(r['audit_introduced_errors'])
            assert_close(raw_errors + changes, float(r['final_untrained_fp']) + float(r['final_untrained_fn']))
    for r in read(DEST / 'summary.csv'):
        ms, ps = mm[key(r)], pp[key(r)]
        assert len(ms) == 5 and len(ps) == 100
        assert int(float(r['fitted_models'])) == sum(x['one_class'] == 'False' for x in ms)
        for metric in ['precision', 'recall', 'f1', 'fpr']:
            values = [float(x['heldout_lr_' + metric]) for x in ms if x['heldout_lr_' + metric] != '']
            assert int(float(r['n_heldout_lr_' + metric])) == len(values)
            assert_close(number(r['mean_heldout_lr_' + metric]), statistics.fmean(values) if values else None)
        for name in ['api_cost_cny', 'api_savings_fraction', 'final_all_precision', 'final_all_recall']:
            assert_close(float(r['mean_' + name]), statistics.fmean(float(x[name]) for x in ps))
    sources = json.loads((DEST / 'source-hashes.json').read_text())
    extra = 'experiments/artifacts/dbpedia-film-10k-p001-v1/confidence-routing-2026-12-08/results.json'
    sources[extra] = hashlib.sha256((ROOT.parent / extra).read_bytes()).hexdigest()
    manifest = json.loads((ROOT.parent / 'windows-qwen-handoff/MANIFEST.json').read_text())['files']
    for name, digest in sources.items():
        assert hashlib.sha256((ROOT.parent / name).read_bytes()).hexdigest() == digest == manifest[name]['sha256'], name
    result = dict(model_attempts=len(models), verified_fitted_models=checked, one_class_NA=unavailable,
                  historical_records=len(historical), historical_fitted_records_verified=historical_checked,
                  policy_stage_records=len(policies), summary_cells=572, old_source_hashes_verified=len(sources),
                  heldout_rows=20000, heldout_positives=200, heldout_metrics_denominators_verified=True,
                  independent_coefficient_decisions_match=True, cost_and_error_accounting_verified=True,
                  historical_one_class_cost_provenance_verified=True,
                  new_API_calls=0, new_data=False, fresh_confirmation=False)
    (DEST / 'verification.json').write_text(json.dumps(result, indent=2) + '\n')
    report = ROOT / 'lr-stage-diagnostics-report.md'
    for link in re.findall(r'\]\(([^)]+)\)', report.read_text()):
        assert (report.parent / link).exists(), link
    print(json.dumps(result), flush=True)


if __name__ == '__main__': main()
