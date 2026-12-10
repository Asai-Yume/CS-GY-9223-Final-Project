"""Check original API receipts and score Full B and historical A on matched comments."""
from collections import Counter
import csv
from datetime import datetime
import json
from zoneinfo import ZoneInfo

import toxic_b_scale_scan as scan
from toxic_prompt_b_payoff import csv_out

ab = scan.ab


def amount_units(raw):
    use = raw['usage']
    assert use['prompt_tokens'] == use['prompt_cache_hit_tokens'] + use['prompt_cache_miss_tokens']
    assert use['total_tokens'] == use['prompt_tokens'] + use['completion_tokens']
    local = datetime.fromtimestamp(raw['created'], ZoneInfo('Asia/Shanghai'))
    assert local.date().isoformat() == '2026-12-09'
    peak = 9 <= local.hour < 12 or 14 <= local.hour < 18
    return (2 if peak else 1) * (2 * use['prompt_cache_hit_tokens'] + 100 * use['prompt_cache_miss_tokens']
                                  + 400 * use['completion_tokens'])


def verify():
    all_rows, pilot, dev, holdout = scan.partitions()
    with (scan.OUT / 'observations-all.csv').open() as stream:
        observations = {row['row_id']: row for row in csv.DictReader(stream)}
    truth = {r['row_id']: r['reference_label'] for r in
             ab.toxic.read_jsonl(ab.toxic.DATA / ab.POOL / 'reference-labels.jsonl')}
    assert len(observations) == len(truth) == len(all_rows) == 49880
    raw_ids, selected_ids, seen_paths, matched = set(), set(), set(), {}
    new_amount, old_amount, repairs = 0, 0, []
    for row in all_rows:
        uid = row['row_id']
        source = [p for p in (ab.attempt_paths(row, 'B') if uid in pilot else
                              [scan.attempt_path(row, n) for n in range(1, 5)]) if p.is_file()]
        if uid not in pilot:
            seen_paths.update(source)
        value, label, valid_id = 0, None, None
        for path in source:
            r = json.loads(path.read_text())
            assert uid == r['row_id'] and row['content_hash'] == r['content_hash']
            body = ab.payload(row, 'B')
            if r.get('repair'):
                body['messages'][1] = ab.toxic.repair_request_for(row)['messages'][1]
                repairs.append(uid)
            assert r['request_hash'] == ab.api.digest(body)
            assert r['http_status'] == 200 and r['response']['id'] not in raw_ids
            raw = r['response']
            raw_ids.add(raw['id'])
            value += amount_units(raw)
            answer = raw['choices'][0]['message']['content'].strip().lower()
            if answer in ('yes', 'no'):
                assert valid_id is None and not raw['choices'][0]['message'].get('reasoning_content')
                assert ab.api.inspect_response(raw)['prediction'] == int(answer == 'yes')
                valid_id, label = raw['id'], int(answer == 'yes')
        obs = observations[uid]
        assert valid_id and valid_id == obs['response_id'] and valid_id not in selected_ids
        selected_ids.add(valid_id)
        assert int(obs['B']) == label and int(obs['attempts']) == len(source) and int(obs['unknown_usage_attempts']) == 0
        assert abs(float(obs['cost_cny']) - value / 1e8) < 1e-12
        if uid in pilot:
            old_amount += value
        else:
            new_amount += value
        digest = ab.api.digest(ab.toxic.request_for(row))
        previous = json.loads((ab.toxic.OUT / 'cache' / (digest + '.json')).read_text())
        assert previous['request_hash'] == digest and previous['content_hash'] == row['content_hash'] and previous['row_id'] == uid
        a = ab.api.inspect_response(ab.toxic.label_response(previous))['prediction']
        a_units = sum(amount_units(response) for response in ab.toxic.all_responses(previous))
        assert abs(a_units / 1e8 - previous['cost_cny']) < 1e-12
        matched[uid] = (truth[uid], label, value, a, a_units)
    assert set((scan.OUT / 'attempts').rglob('*.json')) == seen_paths
    ledger = json.loads((scan.OUT / 'scan-summary.json').read_text())
    assert len(raw_ids) == ledger['new_attempts'] + 1200 and len(selected_ids) == 49880
    assert abs(ledger['new_known_cny'] - new_amount / 1e8) < 1e-8
    assert abs(ledger['reuse_cny'] - old_amount / 1e8) < 1e-8
    ids = lambda rows: [r['row_id'] for r in rows]
    pools = {'pilot': sorted(pilot), 'dev10k': ids(dev), 'holdout': ids(holdout), 'all': ids(all_rows),
             'rare1': ids(ab.toxic.rows_for('p1pct/40k')), 'rare01': ids(ab.toxic.rows_for('p0p1pct/40k'))}
    assert set(pools['dev10k']).isdisjoint(pools['holdout'])
    assert pilot.isdisjoint(pools['dev10k'] + pools['holdout'])
    baselines = []
    for name, keys in pools.items():
        for arm, idx in [('B', 1), ('historical_A', 3)]:
            count = Counter((matched[i][0], matched[i][idx]) for i in keys)
            tp, fp, fn, tn = [count[k] for k in [(1, 1), (0, 1), (1, 0), (0, 0)]]
            baselines.append({'scenario': name, 'prompt': arm, 'n': len(keys), 'positives': tp + fn,
                              'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn, 'precision': tp / (tp + fp),
                              'recall': tp / (tp + fn), 'fpr': fp / (tn + fp),
                              'api_cny': sum(matched[i][idx + 1] for i in keys) / 1e8})
    csv_out(scan.OUT / 'full-baselines.csv', baselines)
    ab.save(scan.OUT / 'scan-verification.json', {'rows': len(selected_ids), 'unique_B_receipts': len(raw_ids),
            'matched_prior_A_rows': len(matched), 'new_cost_cny': new_amount / 1e8, 'reused_cost_cny': old_amount / 1e8,
            'independently_recomputed_billing': True, 'repair_rows': repairs, 'split_overlap': 0})
    print(f'Verified {len(raw_ids):,} B receipts, {len(matched):,} historical A records, matched labels and billing.')


if __name__ == '__main__':
    verify()
