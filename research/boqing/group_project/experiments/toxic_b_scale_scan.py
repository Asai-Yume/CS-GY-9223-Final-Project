"""Expand the frozen Toxic prompt B, reusing the 1,200 paid pilot responses."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import fcntl
import getpass
import json
import os
import threading
import time

import requests
import toxic_prompt_ab as ab
from scan_toxic import cost_for

OUT = ab.toxic.ROOT / 'artifacts/toxic-b-scale-v1'
PILOT = ab.toxic.ROOT / 'artifacts/toxic-prompt-b-payoff-v1'
CONCURRENCY = 128
CAP_CNY = 25


def partitions():
    all_rows = ab.toxic.rows_for(ab.POOL)
    previous = json.loads((ab.OUT / 'plan.json').read_text())
    pilot = {r['row_id'] for r in previous['sample']}
    reviewed = set(previous['excluded_published_examples'])
    held_back = pilot | reviewed
    fresh = [r for r in all_rows if r['row_id'] not in held_back]
    assert len(all_rows) == 49880 and len(fresh) == 48642 and pilot.isdisjoint(reviewed)
    return all_rows, pilot, fresh[:10000], fresh[10000:]


def freeze(all_rows, pilot, development, confirmation):
    plan = {
        'system_prompt': ab.PROMPTS['B'], 'request_config': ab.toxic.CONFIG, 'endpoint': ab.api.API,
        'source_pool': ab.POOL, 'fixed_pilot_policies_sha256': ab.toxic.sha(PILOT / 'seed-stability.csv'),
        'pilot_protocol_sha256': ab.toxic.sha(PILOT / 'plan.json'), 'pilot_ab_sha256': ab.toxic.sha(ab.OUT / 'plan.json'),
        'counts': {'all': len(all_rows), 'pilot_reused': len(pilot), 'development': len(development),
                   'independent_confirmation': len(confirmation), 'historical_examples_excluded_from_splits': 38},
        'split_rule': 'Use the existing shuffled natural pool order. Exclude 1200 pilot rows and 38 previously illustrated comments. First 10k are development, the rest confirmation.',
        'split_hashes': {name: ab.api.digest([r['row_id'] for r in rows]) for name, rows in
                         [('development', development), ('confirmation', confirmation), ('all', all_rows)]},
        'primary': 'Transfer all five-seed-stable pilot settings without tuning. Show measured P/R and API margin even when the respective quality tolerances are missed.',
        'secondary': 'Search the same pilot grid on the 10k development rows. Lock cheapest audited choices with both metrics within 0, 1, 2, 5, 10 percentage points of Full B in all five seed means. Always allow Full B. Evaluate on the disjoint confirmation rows, entire pool and two existing 40k rarity pools. Do not tune on confirmation.',
        'stress_pools': ['p1pct/40k', 'p0p1pct/40k'], 'model_seeds': ab.toxic.SEEDS, 'audit_draws': 20,
        'extra_reference': 'Historical Full A on matched rows, not a simultaneous prompt A/B.',
        'limits': {'api_cny': CAP_CNY, 'concurrency': CONCURRENCY, 'max_new_attempts_per_row': 4},
        'failed_response': 'Retry transient failures. Retry the identical primary body once on invalid format, then use the existing literal-comment format-repair wrapper with the same B system prompt. Record and charge every response with usage.',
        'cost': 'China list prices on timestamped usage. Persist any unobserved billing separately.',
    }
    path = OUT / 'plan.json'
    if path.exists():
        assert json.loads(path.read_text()) == plan
    else:
        ab.save(path, plan)


def body_for(row, repair):
    if not repair:
        return ab.payload(row, 'B')
    body = ab.toxic.repair_request_for(row)
    body['messages'][0]['content'] = ab.PROMPTS['B']
    return body


def attempt_path(row, attempt):
    number = int(row['row_id'].rsplit('/', 1)[-1])
    return OUT / 'attempts' / f'{number // 1000:02d}' / f'{number}-{attempt}.json'


def extract(row, records, pilot=False):
    known_cost, unknown, formats = 0., 0, 0
    valid = []
    for record in records:
        is_repair = bool(record.get('repair', False))
        assert record['row_id'] == row['row_id'] and record['content_hash'] == row['content_hash']
        assert record['request_hash'] == ab.api.digest(body_for(row, is_repair))
        raw = record.get('response')
        if raw and raw.get('usage'):
            known_cost += cost_for(raw)[0]
        else:
            unknown += 1
        label = ab.prediction(record)
        if label is not None:
            assert raw['model'] == ab.toxic.CONFIG['model']
            valid.append((label, raw, is_repair))
        elif raw:
            formats += 1
    if not valid:
        return None
    assert len(valid) == 1
    label, raw, repair = valid[0]
    return {'row_id': row['row_id'], 'content_hash': row['content_hash'], 'B': label, 'cost_cny': known_cost,
            'attempts': len(records), 'unknown_usage_attempts': unknown, 'invalid_format': formats,
            'repair': int(repair), 'pilot_reuse': int(pilot), 'response_id': raw['id'],
            'model': raw['model'], 'fingerprint': raw.get('system_fingerprint')}


def write_index(name, rows, results):
    path = OUT / f'observations-{name}.csv'
    with path.with_suffix('.tmp').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[rows[0]['row_id']]))
        writer.writeheader()
        for row in rows:
            writer.writerow(results[row['row_id']])
    path.with_suffix('.tmp').replace(path)


def scan(all_rows, pilot, development, confirmation):
    results, partial = {}, {}
    ledger = {'new_cost_cny': 0., 'unknown_billing_allowance': 0., 'inflight_allowance': 0.}
    for row in all_rows:
        old = row['row_id'] in pilot
        paths = ab.attempt_paths(row, 'B') if old else [attempt_path(row, i) for i in range(1, 5)]
        records = [json.loads(path.read_text()) for path in paths if path.is_file()]
        result = extract(row, records, old)
        if not old:
            for rec in records:
                if rec.get('response', {}).get('usage'):
                    ledger['new_cost_cny'] += cost_for(rec['response'])[0]
                else:
                    ledger['unknown_billing_allowance'] += rec['reserved_cny']
        if result:
            results[row['row_id']] = result
        elif records:
            partial[row['row_id']] = records
        assert not old or result is not None
    todo = [r for r in all_rows if r['row_id'] not in results]
    print(f'Reusing {len(results):,} verified responses. New rows remaining: {len(todo):,}.', flush=True)
    key = (os.environ.get('DEEPSEEK_API_KEY') or getpass.getpass('DeepSeek API key (hidden): ')) if todo else None
    local = threading.local()
    lock, stop = threading.Lock(), threading.Event()

    def classify(row):
        records = partial.get(row['row_id'], []).copy()
        for attempt in range(len(records) + 1, 5):
            if stop.is_set():
                return None
            repair = sum(1 for r in records if r.get('response') is not None and ab.prediction(r) is None) >= 2
            body = body_for(row, repair)
            reserve = (len(json.dumps(body).encode()) + 512) * 2 / 1e6 + 8 * 8 / 1e6
            with lock:
                if sum(ledger.values()) + reserve > CAP_CNY:
                    stop.set()
                    raise RuntimeError('Scan spending allowance reached.')
                ledger['inflight_allowance'] += reserve
            record = {'row_id': row['row_id'], 'content_hash': row['content_hash'], 'arm': 'B',
                      'request_hash': ab.api.digest(body), 'attempt': attempt, 'repair': repair,
                      'sent_at_utc': ab.api.now(), 'http_status': None, 'reserved_cny': reserve}
            if not hasattr(local, 'session'):
                local.session = requests.Session()
            try:
                response = local.session.post(ab.api.API, json=body, headers={'Authorization': 'Bearer ' + key},
                                             timeout=(10, 70), allow_redirects=False)
                record['http_status'] = response.status_code
                if response.status_code == 200:
                    record['response'] = response.json()
            except (requests.RequestException, ValueError) as error:
                record['error_type'] = type(error).__name__
            ab.save(attempt_path(row, attempt), record)
            records.append(record)
            with lock:
                ledger['inflight_allowance'] -= reserve
                if record.get('response', {}).get('usage'):
                    ledger['new_cost_cny'] += cost_for(record['response'])[0]
                else:
                    ledger['unknown_billing_allowance'] += reserve
            result = extract(row, records)
            if result:
                return result
            if record['http_status'] in (400, 401, 402, 403, 404):
                stop.set()
                raise RuntimeError(f"DeepSeek returned HTTP {record['http_status']}.")
            if attempt < 4:
                time.sleep(attempt)
        return None

    if todo:
        first = classify(todo[0])
        if not first:
            raise RuntimeError('First missing row has no valid response. Its attempts were retained.')
        results[first['row_id']] = first
    assigned = {r['row_id'] for r in development + confirmation}
    other = [r for r in all_rows if r['row_id'] not in pilot and r['row_id'] not in assigned]
    for name, rows in [('dev10k', development), ('holdout', confirmation), ('reviewed', other)]:
        missing = [r for r in rows if r['row_id'] not in results]
        with ThreadPoolExecutor(max_workers=CONCURRENCY) as executor:
            futures = [executor.submit(classify, row) for row in missing]
            for future in as_completed(futures):
                result = future.result()
                if result:
                    results[result['row_id']] = result
                    if len(results) % 5000 == 0:
                        print(f"{len(results):,}/49,880 verified. New usage ¥{ledger['new_cost_cny']:.3f}.", flush=True)
        if any(r['row_id'] not in results for r in rows):
            raise RuntimeError(f'Incomplete {name} scan. All attempt records are retained.')
        write_index(name, rows, results)
        print(f'{name}: {len(rows):,} verified and indexed.', flush=True)
    write_index('all', all_rows, results)
    assert len(results) == len({r['response_id'] for r in results.values()}) == 49880
    total = sum(r['cost_cny'] for r in results.values())
    cached = sum(results[k]['cost_cny'] for k in pilot)
    assert abs(total - cached - ledger['new_cost_cny']) < 1e-8
    summary = {'complete': True, 'rows': len(results), 'reused_rows': len(pilot), 'new_rows': len(results) - len(pilot),
               'new_attempts': sum(r['attempts'] for r in results.values() if not r['pilot_reuse']),
               'unknown_usage_attempts': sum(r['unknown_usage_attempts'] for r in results.values()),
               'format_repairs': sum(r['repair'] for r in results.values()),
               'invalid_format_attempts': sum(r['invalid_format'] for r in results.values()),
               'new_known_cny': ledger['new_cost_cny'], 'reuse_cny': cached, 'full_cny': total,
               'fingerprints': dict(Counter(r['fingerprint'] for r in results.values())),
               'unknown_billing_allowance': ledger['unknown_billing_allowance']}
    ab.save(OUT / 'scan-summary.json', summary)
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'scan'])
    action = parser.parse_args().action
    all_rows, pilot, development, confirmation = partitions()
    freeze(all_rows, pilot, development, confirmation)
    if action == 'scan':
        with (OUT / 'scan.lock').open('a') as stream:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            scan(all_rows, pilot, development, confirmation)
    else:
        print(f'Plan fixed: {len(development):,} development, {len(confirmation):,} confirmation, {len(all_rows):,} total.')
