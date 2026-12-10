"""Query only the25 supplemental negatives for the frozen prevalence grid."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import getpass
import json
import threading
import time
import urllib.error
import deepseek_smoke as s
from grid_ab import DEST, check_frozen
from scale_query import cost_for
WORKERS = 128
NEW_BUDGET_CNY = 1.


def scan():
    check_frozen()
    rows = s.jsonl(DEST / 'new-inputs.jsonl'); assert len(rows) == 25
    old = {}; missing = []
    for row in rows:
        path = DEST / 'cache' / (s.digest(s.request_for(row)) + '.json')
        if path.exists():
            record = json.loads(path.read_text())
            assert record['prediction'] == s.inspect_response(record['response'])['prediction']
            old[row['row_id']] = record
        else:
            missing.append(row)
    if not missing:
        print('All25 supplemental labels cached; no API calls.', flush=True)
        return
    key = getpass.getpass('DeepSeek API key (hidden): ')
    metadata = s.fetch_json('https://api.deepseek.com/models', key=key)
    assert any(r['id'] == 'deepseek-flash' for r in metadata['data'])
    s.save(DEST / 'api-preflight.json', {'checked_at_utc': s.now(), 'models': metadata, 'credential_saved': False})
    stamp = str(time.time_ns()); lock = threading.Lock(); stop = threading.Event()
    prior_cost = sum(r['cost_cny'] for r in old.values())
    failed_reservations = sum(json.loads(p.read_text())['reservation_cny'] for p in (DEST / 'errors').glob('*.json'))
    ledger = {'new_requests': 0, 'successful_new_responses': 0, 'http_failures': 0, 'parse_failures': 0,
              'known_new_cost_cny': 0., 'reserved_cny': failed_reservations, 'prior_cost_cny': prior_cost,
              'reused_supplemental_responses': len(old), 'reused_parent_responses': 50450}
    started = time.perf_counter()

    def query(row):
        payload = s.request_for(row); request_hash = s.digest(payload)
        reservation = (len(json.dumps(payload).encode()) + 512) * 2 / 1e6 + 8 * 8 / 1e6
        for attempt in range(2):
            with lock:
                if stop.is_set() or prior_cost + ledger['known_new_cost_cny'] + ledger['reserved_cny'] + reservation > NEW_BUDGET_CNY:
                    stop.set(); return None
                ledger['reserved_cny'] += reservation; ledger['new_requests'] += 1
            sent, before = s.now(), time.perf_counter()
            try:
                raw = s.fetch_json(s.API, payload, key)
            except (urllib.error.URLError, TimeoutError, ValueError, OSError) as exc:
                status = getattr(exc, 'code', None)
                with lock:
                    ledger['http_failures'] += 1
                s.save(DEST / 'errors' / f'{stamp}-{request_hash}-{attempt}.json',
                       {'row_id': row['row_id'], 'attempt': attempt, 'http_status': status, 'error_type': type(exc).__name__,
                        'billing': 'unknown', 'sent_at_utc': sent, 'reservation_cny': reservation})
                if status in (400, 401, 402, 403, 404):
                    stop.set()
                if attempt == 0 and not stop.is_set():
                    time.sleep(1); continue
                return None
            path = DEST / 'cache' / (request_hash + '.json')
            record = {'row_id': row['row_id'], 'request_hash': request_hash, 'content_hash': row['content_hash'],
                      'sent_at_utc': sent, 'latency_seconds': time.perf_counter() - before, 'attempt': attempt, 'response': raw}
            s.save(path, record)
            try:
                cost, window = cost_for(raw)
                with lock:
                    ledger['known_new_cost_cny'] += cost; ledger['reserved_cny'] -= reservation
                record.update({'cost_cny': cost, 'pricing_window': window}); s.save(path, record)
                record['prediction'] = s.inspect_response(raw)['prediction']; s.save(path, record)
                with lock:
                    ledger['successful_new_responses'] += 1
                return record
            except (ValueError, TypeError, KeyError):
                with lock:
                    ledger['parse_failures'] += 1
                stop.set(); return None

    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        for future in as_completed([pool.submit(query, row) for row in missing]):
            record = future.result()
            if record is not None:
                old[record['row_id']] = record
    key = None
    summary = {'created_at_utc': s.now(), 'complete': len(old) == 25, 'completed_rows': len(old),
               'wall_seconds': time.perf_counter() - started, 'ledger_this_invocation': ledger,
               'new_calls_scope': 'Supplemental25 negative records only; no duplicate parent calls.'}
    s.save(DEST / ('live-invocation-' + stamp + '.json'), summary)
    s.save(DEST / 'supplemental-scan-summary.json', summary)
    print(json.dumps(summary, indent=2), flush=True)
    assert summary['complete'], 'Partial supplemental scan retained; resume only missing rows.'


if __name__ == '__main__':
    scan()
