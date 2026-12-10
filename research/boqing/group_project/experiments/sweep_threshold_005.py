"""Frozen-model threshold sensitivity in .005 increments, using only cached labels."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

import deepseek_smoke as s
from confidence_routing import DEST as PARENT, SEEDS, save_csv
from curation_study import audit_output
from diagnose_lr import load, passes
from proxy_pilot import metrics

DEST = PARENT / 'threshold-grid-0005'
THRESHOLDS = [i / 200 for i in range(21)] + [.2, .5, 1.]
STAGES = ['training', 'routing', 'audit', 'fallback']


def main():
    DEST.mkdir(exist_ok=True)
    plan = {
        'created_at_utc': s.now(), 'thresholds': THRESHOLDS, 'step': .005,
        'dense_range': [0., .1], 'broad_controls': [.2, .5, 1.],
        'method': 'nearest_neighbor', 'training_budget': 1000, 'LR_C': 10,
        'model_seeds': SEEDS, 'audit_replicates_per_model': 20,
        'audit_seed': '900000 + model_seed*100 + replicate; replicate=0..19',
        'models': 'Reuse saved scores and training IDs. No retraining or sample reselection.',
        'routing': 'Retain paid training answers; score >= threshold routes unknown rows to DeepSeek; lower scores provisionally no.',
        'audit': 'Unchanged curation_study.audit_output; same five checkpoints, bounds, .9 precision/recall lower-bound targets.',
        'quality': 'Audit targets cached DeepSeek oracle; separate final quality against dataset reference labels.',
        'scope': 'User-requested exploratory development sweep after earlier comparisons, not fresh confirmation; no simultaneous/post-selection guarantee.',
        'cost': 'Historical CNY valuation of unique training+routing+audit+fallback rows; local compute unpriced; no live latency claim.',
        'new_api_calls': 0, 'new_model_fits': 0,
    }
    if (DEST / 'plan.json').exists():
        existing = json.loads((DEST / 'plan.json').read_text())
        assert {k: v for k, v in existing.items() if k != 'created_at_utc'} == {k: v for k, v in plan.items() if k != 'created_at_utc'}
    else:
        s.save(DEST / 'plan.json', plan)
    protected = [p for p in PARENT.rglob('*') if p.is_file() and DEST not in p.parents]
    before = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in protected}
    _, _, X, oracle, reference, costs = load()
    arrays = np.load(PARENT / 'model-scores-and-training.npz')
    prior = {}
    for path, threshold_field in [(PARENT / 'audit-randomness-runs.csv', 'policy'),
                                  (PARENT / 'threshold-003-followup/per-run.csv', 'threshold')]:
        with path.open(encoding='utf-8-sig') as f:
            for r in csv.DictReader(f):
                if r.get('audit_group', 'repeated') != 'repeated' or r[threshold_field] == 'original_proxy':
                    continue
                prior[int(r['model_seed']), int(r['audit_replicate']), float(r[threshold_field])] = r
    records = []; looks = []; reproduced = 0
    masks = {name: [] for name in STAGES + ['known', 'output']}
    for seed in SEEDS:
        prefix = f'nearest_neighbor_{seed}_1000'
        train = arrays[prefix + '_train']; score = arrays[prefix + '_score']
        trained = np.zeros(len(X), bool); trained[train] = True
        for threshold in THRESHOLDS:
            routed = (~trained) & (score >= threshold)
            initial = trained | routed
            prediction = np.zeros(len(X), int); prediction[initial] = oracle[initial]
            for replicate in range(20):
                audit_seed = 900000 + seed * 100 + replicate
                a, output, paid = audit_output(prediction, np.flatnonzero(initial), oracle,
                                                reference, costs, audit_seed, 1000)
                order = np.random.default_rng(np.random.SeedSequence([audit_seed, 1000, 1])).permutation(np.flatnonzero(~initial))
                audited = np.zeros(len(X), bool); audited[order[:a['audit_labels']]] = True
                fallback = paid & (~initial) & (~audited)
                stages = dict(zip(STAGES, [trained, routed, audited, fallback]))
                assert np.all(sum(mask.astype(int) for mask in stages.values()) <= 1)
                assert np.array_equal(paid, trained | routed | audited | fallback)
                assert np.array_equal(output[paid], oracle[paid]) and not output[~paid].any()
                m = metrics(output, reference); om = metrics(output, oracle)
                row = {
                    'run_id': len(records), 'model_seed': seed, 'threshold': threshold,
                    'audit_replicate': replicate, 'audit_seed': audit_seed,
                    'unique_oracle_labels': int(paid.sum()), 'api_cost_cny': float(costs[paid].sum()),
                    'api_savings_fraction': 1 - float(costs[paid].sum() / costs.sum()),
                    'audit_pass': a['audit_pass'], 'fallback': a['fallback'],
                    'stop_fraction': a['looks'][-1]['fraction'],
                    'precision_lower_bound': a['looks'][-1]['precision_lower'],
                    'recall_lower_bound': a['looks'][-1]['recall_lower'],
                    'auto_no_retained': int((~paid).sum()),
                    'pre_skipped_oracle_positives': int(oracle[~initial].sum()),
                    'pre_skipped_reference_positives': int(reference[~initial].sum()),
                    'differences_from_full_oracle': int((output != oracle).sum()),
                    'reference_quality_pass': passes(m), 'oracle_quality_pass': passes(om),
                    **{f'reference_{k}': v for k, v in m.items()},
                    **{f'oracle_{k}': v for k, v in om.items()},
                }
                for name, mask in stages.items():
                    row[name + '_labels'] = int(mask.sum())
                    row[name + '_cost_cny'] = float(costs[mask].sum())
                assert row['unique_oracle_labels'] == a['unique_oracle_labels']
                assert abs(row['api_cost_cny'] - a['logical_api_cost_cny']) < 1e-12
                assert abs(sum(row[name + '_cost_cny'] for name in STAGES) - row['api_cost_cny']) < 1e-12
                old = prior.get((seed, replicate, threshold))
                if old:
                    assert row['unique_oracle_labels'] == int(old['unique_oracle_labels'])
                    assert abs(row['api_cost_cny'] - float(old['api_cost_cny'])) < 1e-12
                    assert row['stop_fraction'] == float(old['stop_fraction'])
                    assert m['precision'] == float(old['reference_precision'])
                    assert m['recall'] == float(old['reference_recall'])
                    reproduced += 1
                for name, mask in {**stages, 'known': paid, 'output': output.astype(bool)}.items():
                    masks[name].append(np.packbits(mask))
                looks.append({'run_id': row['run_id'], 'looks': a['looks']})
                records.append(row)
        print('Completed frozen NN model', seed, 'policies', len(records), flush=True)
    save_csv(DEST / 'per-run.csv', records)
    np.savez_compressed(DEST / 'policy-masks.npz', **{name: np.stack(values) for name, values in masks.items()})
    with (DEST / 'audit-looks.jsonl').open('w') as f:
        for r in looks:
            f.write(json.dumps(r) + '\n')
    summaries = []
    for threshold in THRESHOLDS:
        runs = [r for r in records if r['threshold'] == threshold]
        rec = {'threshold': threshold, 'audit_runs': len(runs), 'fixed_models': len(SEEDS)}
        names = ['api_cost_cny', 'api_savings_fraction', 'unique_oracle_labels', 'auto_no_retained',
                 'reference_precision', 'reference_recall', 'oracle_precision', 'oracle_recall',
                 'pre_skipped_oracle_positives', 'pre_skipped_reference_positives']
        names += [stage + suffix for stage in STAGES for suffix in ['_labels', '_cost_cny']]
        for name in names:
            values = [r[name] for r in runs]
            rec['mean_' + name] = float(np.mean(values))
            rec['min_' + name] = min(values); rec['max_' + name] = max(values)
        for fraction in [.05, .2, .5, .8, 1.]:
            rec[f'stops_at_{fraction:g}'] = sum(r['stop_fraction'] == fraction for r in runs)
        for name in ['audit_pass', 'fallback', 'reference_quality_pass', 'oracle_quality_pass']:
            rec[name + '_count'] = sum(r[name] for r in runs)
        rec['census_count'] = sum(r['unique_oracle_labels'] == len(X) for r in runs)
        rec['outputs_matching_full_oracle'] = sum(r['differences_from_full_oracle'] == 0 for r in runs)
        summaries.append(rec)
    s.save(DEST / 'summary.json', summaries); save_csv(DEST / 'summary.csv', summaries)
    by_model = []
    for seed in SEEDS:
        for threshold in THRESHOLDS:
            group = [r for r in records if r['model_seed'] == seed and r['threshold'] == threshold]
            by_model.append({'model_seed': seed, 'threshold': threshold, 'audit_runs': len(group),
                             'mean_api_cost_cny': float(np.mean([r['api_cost_cny'] for r in group])),
                             'mean_unique_oracle_labels': float(np.mean([r['unique_oracle_labels'] for r in group])),
                             'stops_at50': sum(r['stop_fraction'] == .5 for r in group),
                             'stops_at80': sum(r['stop_fraction'] == .8 for r in group)})
    save_csv(DEST / 'by-model.csv', by_model)
    assert all(hashlib.sha256(p.read_bytes()).hexdigest() == before[str(p)] for p in protected)
    sources = [Path(__file__), PARENT / 'model-scores-and-training.npz',
               PARENT.parents[2] / 'curation_study.py', PARENT.parents[2] / 'proxy_pilot.py']
    s.save(DEST / 'verification.json', {
        'policies_verified': len(records), 'earlier_runs_reproduced': reproduced,
        'previous_routing_artifacts_unchanged': len(protected),
        'stage_costs_and_output_provenance': 'passed',
        'mask_order': 'Array row equals run_id in per-run.csv; unpackbits truncated to 10000 rows.',
        'full_scan_api_cost_cny': float(costs.sum()),
        'source_sha256': {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        'new_api_calls': 0, 'new_model_fits': 0,
    })
    compact = [{k: r[k] for k in ['threshold', 'mean_api_cost_cny', 'mean_unique_oracle_labels',
                                  'mean_api_savings_fraction', 'audit_pass_count', 'reference_quality_pass_count']}
               for r in summaries]
    print(json.dumps(compact, indent=2))


if __name__ == '__main__':
    main()
