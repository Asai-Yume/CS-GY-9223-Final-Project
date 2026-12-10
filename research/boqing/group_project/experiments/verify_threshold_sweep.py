"""Independently reconstruct the sweep's paid rows, outputs, and cost ledger."""
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

import deepseek_smoke as s
from diagnose_lr import load
from proxy_pilot import metrics
from sweep_threshold_005 import DEST, PARENT, STAGES, THRESHOLDS


def main():
    _, _, X, oracle, reference, costs = load()
    with (DEST / 'per-run.csv').open(encoding='utf-8-sig') as f:
        records = list(csv.DictReader(f))
    arrays = np.load(PARENT / 'model-scores-and-training.npz')
    masks = np.load(DEST / 'policy-masks.npz')
    looks = [json.loads(line) for line in (DEST / 'audit-looks.jsonl').read_text().splitlines()]
    assert len(records) == len(THRESHOLDS) * 5 * 20 == len(looks)
    controls = 0
    for r in records:
        run = int(r['run_id']); seed = int(r['model_seed']); threshold = float(r['threshold'])
        ms = {name: np.unpackbits(masks[name][run])[:len(X)].astype(bool)
              for name in STAGES + ['known', 'output']}
        prefix = f'nearest_neighbor_{seed}_1000'
        expected_train = np.zeros(len(X), bool); expected_train[arrays[prefix + '_train']] = True
        assert np.array_equal(ms['training'], expected_train)
        assert np.array_equal(ms['routing'], (~expected_train) & (arrays[prefix + '_score'] >= threshold))
        initial = ms['training'] | ms['routing']
        rejected = np.flatnonzero(~initial)
        order = np.random.default_rng(np.random.SeedSequence([int(r['audit_seed']), 1000, 1])).permutation(rejected)
        expected_audit = np.zeros(len(X), bool)
        expected_audit[order[:math.ceil(len(rejected) * float(r['stop_fraction']))]] = True
        assert np.array_equal(ms['audit'], expected_audit)
        assert np.all(sum(ms[name].astype(int) for name in STAGES) <= 1)
        assert np.array_equal(ms['known'], initial | ms['audit'] | ms['fallback'])
        if r['fallback'] == 'True':
            assert ms['known'].all()
        else:
            assert not ms['fallback'].any()
        assert not ms['output'][~ms['known']].any()
        assert np.array_equal(ms['output'][ms['known']], oracle[ms['known']])
        for name in STAGES:
            assert ms[name].sum() == int(r[name + '_labels'])
            assert abs(costs[ms[name]].sum() - float(r[name + '_cost_cny'])) < 1e-12
        assert ms['known'].sum() == int(r['unique_oracle_labels'])
        assert abs(costs[ms['known']].sum() - float(r['api_cost_cny'])) < 1e-12
        for name, labels in [('reference', reference), ('oracle', oracle)]:
            measured = metrics(ms['output'].astype(int), labels)
            for key, value in measured.items():
                assert abs(value - float(r[name + '_' + key])) < 1e-12
        item = looks[run]
        assert item['run_id'] == run
        assert item['looks'][-1]['fraction'] == float(r['stop_fraction'])
        for look in item['looks'][:-1]:
            assert look['precision_lower'] < .9 or look['recall_lower'] < .9
        last = item['looks'][-1]
        passed = last['precision_lower'] >= .9 and last['recall_lower'] >= .9
        assert passed == (r['audit_pass'] == 'True')
        if threshold == 0:
            assert ms['known'].all() and not ms['audit'].any() and not ms['fallback'].any()
            controls += 1
        if threshold == 1:
            assert not ms['routing'].any() and ms['known'].all()
            controls += 1
    summary = json.loads((DEST / 'summary.json').read_text())
    for item in summary:
        group = [r for r in records if float(r['threshold']) == item['threshold']]
        assert len(group) == item['audit_runs'] == 100
        for field in ['api_cost_cny', 'unique_oracle_labels', 'reference_precision', 'reference_recall']:
            assert abs(np.mean([float(r[field]) for r in group]) - item['mean_' + field]) < 1e-12
        assert sum(int(r['unique_oracle_labels']) == len(X) for r in group) == item['census_count']
    provenance = json.loads((DEST / 'verification.json').read_text())
    for path, digest in provenance['source_sha256'].items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest
    result = {'policies_reconstructed': len(records), 'boundary_controls_checked': controls,
              'paid_masks_output_provenance_stage_costs_and_metrics': 'passed',
              'audit_sampling_and_stopping_reconstructed': True, 'summaries_recomputed': len(summary),
              'new_api_calls': 0, 'new_model_fits': 0}
    s.save(DEST / 'independent-verification.json', result)
    print(json.dumps(result))


if __name__ == '__main__':
    main()
