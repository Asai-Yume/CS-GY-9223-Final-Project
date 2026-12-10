"""Add a user-requested .03 gate to the frozen NN1000 audit-cost comparison."""
import csv
import hashlib
import json

import numpy as np

import deepseek_smoke as s
from confidence_routing import DEST as PARENT, SEEDS, save_csv
from curation_prepare import DEST as CURATION, EVAL
from curation_study import audit_output
from diagnose_lr import load, passes
from proxy_pilot import metrics

DEST = PARENT / 'threshold-003-followup'
THRESHOLDS = [.01, .03, .05]


def main():
    DEST.mkdir(exist_ok=True)
    plan = {
        'created_at_utc': s.now(), 'requested_new_threshold': .03,
        'comparison_thresholds': THRESHOLDS, 'model_seeds': SEEDS,
        'method': 'nearest_neighbor', 'training_budget': 1000, 'LR_C': 10,
        'model_source': 'Existing frozen scores and training IDs; no refitting.',
        'audit_draws': 'Original draw plus 20 repeats per model; summarize separately.',
        'audit_seed': 'Original: model_seed. Repeated: 900000 + model_seed*100 + replicate, replicate=0..19.',
        'audit': 'Unchanged curation_study.audit_output; same bounds and checkpoints.',
        'scope': 'Additional development sensitivity requested after earlier results; not fresh confirmation or a post-selection guarantee.',
        'cost': 'Historical CNY usage valuation, unique training+routing+audit+fallback rows; local compute unpriced.',
        'new_api_calls': 0,
    }
    if not (DEST / 'plan.json').exists():
        s.save(DEST / 'plan.json', plan)
    protected = [p for p in PARENT.rglob('*') if p.is_file() and DEST not in p.parents]
    before = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in protected}
    _, _, X, oracle, reference, costs = load()
    arrays = np.load(PARENT / 'model-scores-and-training.npz')
    with (PARENT / 'audit-randomness-runs.csv').open(encoding='utf-8-sig') as f:
        old_repeats = {(int(r['model_seed']), int(r['audit_replicate']), float(r['policy'])): r
                       for r in csv.DictReader(f) if r['policy'] in ('0.01', '0.05')}
    old_original = {(r['seed'], r['threshold']): r
                    for r in json.loads((PARENT / 'results.json').read_text())['records']
                    if r['method'] == 'nearest_neighbor' and r['budget'] == 1000
                    and r['threshold'] in (.01, .05)}
    results = []; masks = {}; reproduced = 0
    for seed in SEEDS:
        prefix = f'nearest_neighbor_{seed}_1000'
        train = arrays[prefix + '_train']; score = arrays[prefix + '_score']
        trained = np.zeros(len(X), bool); trained[train] = True
        for threshold in THRESHOLDS:
            routed = (~trained) & (score >= threshold)
            initial = trained | routed
            prediction = np.zeros(len(X), int); prediction[initial] = oracle[initial]
            for replicate in [-1] + list(range(20)):
                audit_seed = seed if replicate == -1 else 900000 + seed * 100 + replicate
                a, output, paid = audit_output(prediction, np.flatnonzero(initial), oracle,
                                                reference, costs, audit_seed, 1000)
                rejected = np.flatnonzero(~initial)
                order = np.random.default_rng(np.random.SeedSequence([audit_seed, 1000, 1])).permutation(rejected)
                audited = np.zeros(len(X), bool); audited[order[:a['audit_labels']]] = True
                fallback = paid & (~initial) & (~audited)
                stages = {'training': trained, 'routing': routed, 'audit': audited, 'fallback': fallback}
                assert np.all(sum(mask.astype(int) for mask in stages.values()) <= 1)
                assert np.array_equal(paid, trained | routed | audited | fallback)
                assert np.array_equal(output[paid], oracle[paid]) and not output[~paid].any()
                m = metrics(output, reference)
                row = {'model_seed': seed, 'threshold': threshold,
                       'audit_group': 'original' if replicate == -1 else 'repeated',
                       'audit_replicate': replicate, 'audit_seed': audit_seed,
                       'unique_oracle_labels': int(paid.sum()),
                       'api_cost_cny': float(costs[paid].sum()),
                       'api_savings_fraction': 1 - float(costs[paid].sum() / costs.sum()),
                       'audit_pass': a['audit_pass'], 'fallback': a['fallback'],
                       'stop_fraction': a['looks'][-1]['fraction'],
                       'auto_no_retained': int((~paid).sum()),
                       'pre_skipped_oracle_positives': int(oracle[~initial].sum()),
                       'pre_skipped_reference_positives': int(reference[~initial].sum()),
                       'differences_from_full_oracle': int((output != oracle).sum()),
                       'final_reference_quality_pass': passes(m), **{f'reference_{k}': v for k, v in m.items()}}
                for name, mask in stages.items():
                    row[name + '_labels'] = int(mask.sum())
                    row[name + '_cost_cny'] = float(costs[mask].sum())
                assert row['unique_oracle_labels'] == a['unique_oracle_labels']
                assert abs(row['api_cost_cny'] - a['logical_api_cost_cny']) < 1e-12
                assert abs(sum(row[name + '_cost_cny'] for name in stages) - row['api_cost_cny']) < 1e-12
                if threshold != .03:
                    if replicate == -1:
                        old = old_original[seed, threshold]
                        assert row['unique_oracle_labels'] == old['unique_oracle_labels']
                        assert abs(row['api_cost_cny'] - old['logical_api_cost_cny']) < 1e-12
                        assert m == old['final_reference_metrics']
                    else:
                        old = old_repeats[seed, replicate, threshold]
                        assert row['unique_oracle_labels'] == int(old['unique_oracle_labels'])
                        assert abs(row['api_cost_cny'] - float(old['api_cost_cny'])) < 1e-12
                        assert row['stop_fraction'] == float(old['stop_fraction'])
                        assert m['precision'] == float(old['reference_precision'])
                        assert m['recall'] == float(old['reference_recall'])
                    reproduced += 1
                key = f's{seed}_t{threshold:g}_r{replicate}'
                for name, mask in {**stages, 'known': paid, 'output': output.astype(bool)}.items():
                    masks[key + '_' + name] = np.packbits(mask)
                results.append(row)
        print('Completed frozen NN model', seed, flush=True)
    save_csv(DEST / 'per-run.csv', results)
    np.savez_compressed(DEST / 'policy-masks.npz', **masks)
    summary = []
    for group in ['original', 'repeated']:
        for threshold in THRESHOLDS:
            runs = [r for r in results if r['audit_group'] == group and r['threshold'] == threshold]
            rec = {'audit_group': group, 'threshold': threshold, 'runs': len(runs), 'fixed_models': 5}
            for name in ['api_cost_cny', 'api_savings_fraction', 'unique_oracle_labels', 'training_labels',
                         'routing_labels', 'audit_labels', 'fallback_labels', 'auto_no_retained',
                         'reference_precision', 'reference_recall']:
                values = [r[name] for r in runs]
                rec['mean_' + name] = float(np.mean(values))
                rec['min_' + name] = min(values); rec['max_' + name] = max(values)
            for fraction in [.05, .2, .5, .8, 1.]:
                rec[f'stops_at_{fraction:g}'] = sum(r['stop_fraction'] == fraction for r in runs)
            rec['audit_passes'] = sum(r['audit_pass'] for r in runs)
            rec['final_reference_quality_passes'] = sum(r['final_reference_quality_pass'] for r in runs)
            summary.append(rec)
    s.save(DEST / 'summary.json', summary); save_csv(DEST / 'summary.csv', summary)
    old_test = np.load(CURATION / 'row-level-results.npz')
    test_rows = s.jsonl(EVAL / 'inputs.jsonl')
    test_ref = {r['row_id']: r['reference_label'] for r in s.jsonl(EVAL / 'reference-labels.jsonl')}
    test_y = np.array([test_ref[r['row_id']] for r in test_rows])
    gate_only = []
    for seed in SEEDS:
        for threshold in THRESHOLDS:
            routed = old_test[f'nearest_neighbor_{seed}_1000_test_scores'] >= threshold
            gate_only.append({'model_seed': seed, 'threshold': threshold,
                              'would_route': int(routed.sum()), 'reference_films_discarded': int(test_y[~routed].sum()),
                              'new_api_calls': 0, 'scope': 'Previously seen 20k gate-only diagnostic, not pipeline quality or payoff.'})
    save_csv(DEST / 'reused-20k-gate-only.csv', gate_only)
    assert all(hashlib.sha256(p.read_bytes()).hexdigest() == before[str(p)] for p in protected)
    sources = [__file__, str(PARENT / 'model-scores-and-training.npz'),
               str(PARENT.parents[2] / 'curation_study.py'), str(PARENT.parents[2] / 'proxy_pilot.py')]
    from pathlib import Path
    s.save(DEST / 'verification.json', {'policies_verified': len(results), 'earlier_runs_reproduced': reproduced,
           'previous_routing_artifacts_unchanged': len(protected), 'stage_costs_and_output_provenance': 'passed',
           'source_sha256': {str(p): hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in sources},
           'new_api_calls': 0, 'new_model_fits': 0})
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
