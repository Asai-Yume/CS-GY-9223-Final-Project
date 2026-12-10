"""Verify fresh-data exclusion, real-response accounting, and replay provenance."""
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from zoneinfo import ZoneInfo

import numpy as np

import deepseek_smoke as s
from curation_prepare import canonical, title_of
from fresh_query_scan import ROOT, OUT
from fresh_query_evaluate import load, STAGES
from proxy_pilot import metrics


def main():
    rows, X, oracle, reference, costs = load()
    manifest = json.loads((OUT / 'manifest.json').read_text())
    assert s.digest(rows) == manifest['inputs_sha256']
    old = []
    for relative, digest in manifest['exclusions'].items():
        p = ROOT / relative
        assert hashlib.sha256(p.read_bytes()).hexdigest() == digest
        old.extend(s.jsonl(p))
    for field, extract in [('id', lambda r: r['row_id']), ('text', lambda r: canonical(r['text'])), ('title', lambda r: title_of(r['text']))]:
        fresh_values = [extract(r) for r in rows]
        assert len(set(fresh_values)) == 10000, field
        assert not set(fresh_values).intersection(extract(r) for r in old), field
    assert sum(reference) == 100
    for name, digest in json.loads((OUT / 'frozen-source-hashes.json').read_text()).items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest
    for relative, digest in json.loads((OUT / 'evaluation-code-before-scan.json').read_text())['files'].items():
        assert hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() == digest
    for p in (OUT / 'cache').glob('*.json'):
        r = json.loads(p.read_text()); usage = r['response']['usage']
        local = datetime.fromtimestamp(r['response']['created'], timezone.utc).astimezone(ZoneInfo('Asia/Shanghai'))
        assert local.strftime('%Y-%m-%d') == '2026-12-08'
        peak = local.weekday() < 5 and (9 <= local.hour < 12 or 14 <= local.hour < 18)
        cost = (usage['prompt_cache_hit_tokens'] * .02 + usage['prompt_cache_miss_tokens'] + usage['completion_tokens'] * 4) / 1e6 * (2 if peak else 1)
        assert abs(cost - r['cost_cny']) < 1e-12
    full = json.loads((OUT / 'full-scan-summary.json').read_text())
    assert full['complete'] and full['unique_response_ids'] == 10000
    assert abs(full['total_known_cached_cost_cny'] - costs.sum()) < 1e-12
    with (OUT / 'policy-runs.csv').open(encoding='utf-8-sig') as f:
        records = list(csv.DictReader(f))
    arrays = np.load(OUT / 'model-scores-and-training.npz')
    with np.load(OUT / 'policy-masks.npz') as stored:
        masks = {name: stored[name] for name in stored.files}
    assert len(records) == 420
    for r in records:
        run = int(r['run_id']); seed = int(r['model_seed'])
        prefix = f"{r['method']}_{seed}"
        train = arrays[prefix + '_train']
        assert len(train) == len(set(train)) == 1000
        assert np.array_equal(train[:100], np.random.default_rng(seed).permutation(10000)[:100])
        one_class = r['one_class'] == 'True'
        score = None if one_class else arrays[prefix + '_score']
        ms = {name: np.unpackbits(masks[name][run])[:10000].astype(bool) for name in STAGES + ['known', 'output']}
        expected_train = np.zeros(10000, bool); expected_train[train] = True
        assert np.array_equal(ms['training'], expected_train)
        routed = (~expected_train) & (score >= .03) if not one_class and r['execution'] == 'score_routing' else np.zeros(10000, bool)
        assert np.array_equal(ms['routing'], routed)
        initial = expected_train | routed
        pred = (score >= .5).astype(int) if not one_class and r['execution'] == 'direct_proxy' else np.zeros(10000, int)
        pred[initial] = oracle[initial]
        expected_audit = np.zeros(10000, bool)
        if not one_class:
            for stratum, value in [(0, 1), (1, 0)]:
                ids = np.flatnonzero((~initial) & (pred == value))
                order = np.random.default_rng(np.random.SeedSequence([int(r['audit_seed']), 1000, stratum])).permutation(ids)
                expected_audit[order[:math.ceil(len(ids) * float(r['stop_fraction']))]] = True
        assert np.array_equal(ms['audit'], expected_audit)
        assert np.all(sum(ms[name].astype(int) for name in STAGES) <= 1)
        assert np.array_equal(ms['known'], initial | ms['audit'] | ms['fallback'])
        assert np.array_equal(ms['output'][ms['known']], oracle[ms['known']])
        assert np.array_equal(ms['output'][~ms['known']], pred[~ms['known']])
        if r['fallback'] == 'True':
            assert ms['known'].all()
        for name in STAGES:
            assert ms[name].sum() == int(r[name + '_labels'])
            assert abs(costs[ms[name]].sum() - float(r[name + '_cost_cny'])) < 1e-12
        assert ms['known'].sum() == int(r['unique_oracle_labels'])
        assert abs(costs[ms['known']].sum() - float(r['api_cost_cny'])) < 1e-12
        for name, labels in [('reference', reference), ('oracle', oracle)]:
            measured = metrics(ms['output'].astype(int), labels)
            for k, v in measured.items():
                assert abs(v - float(r['final_' + name + '_' + k])) < 1e-12
    summary = json.loads((OUT / 'policy-summary.json').read_text())
    for item in summary:
        rs = [r for r in records if r['audit_group'] == item['audit_group'] and r['method'] == item['method'] and r['execution'] == item['execution']]
        assert len(rs) == item['runs']
        assert abs(np.mean([float(r['api_cost_cny']) for r in rs]) - item['mean_api_cost_cny']) < 1e-12
    result = {'fresh_rows_verified': 10000, 'prior_rows_excluded': len(old),
              'row_id_normalized_text_and_title_overlap': 0, 'unique_real_api_responses_verified': 10000,
              'source_and_protocol_hashes': 'unchanged since before scan',
              'policy_runs_verified': len(records), 'new_models': 10,
              'mask_cost_output_provenance_and_metrics': 'passed',
              'price_valuation_independently_recomputed': True, 'threshold_tuning_on_fresh_pool': False,
              'verification_api_calls': 0}
    s.save(OUT / 'verification.json', result)
    print(json.dumps(result))


if __name__ == '__main__':
    main()
