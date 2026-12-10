"""One resumable real toxic scan; cache all responses and account for every attempt."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import getpass
import json
import os
import threading
import time
from zoneinfo import ZoneInfo

import numpy as np
import requests

import deepseek_smoke as s
import toxic_experiment as p
from proxy_pilot import metrics


def cost_for(raw):
    stamp = datetime.fromtimestamp(raw['created'], timezone.utc).astimezone(ZoneInfo('Asia/Shanghai'))
    if stamp.date().isoformat() != '2026-12-09':
        raise ValueError('Response date outside frozen pricing/date validation; inspect before proceeding.')
    peak = stamp.weekday() < 5 and (9 <= stamp.hour < 12 or 14 <= stamp.hour < 18)
    u = raw['usage']
    return ((u['prompt_cache_hit_tokens'] * .02 + u['prompt_cache_miss_tokens'] +
             u['completion_tokens'] * 4) / 1e6 * (2 if peak else 1), 'peak' if peak else 'off_peak')


def read_cache():
    cached = {}
    for path in (p.OUT / 'cache').glob('*.json'):
        r = json.loads(path.read_text())
        if 'prediction' not in r or 'cost_cny' not in r:
            raise RuntimeError('A retained response requires inspection; no silent rebilling.')
        assert r['row_id'] not in cached
        cached[r['row_id']] = r
    return cached


def summarize(cached):
    summaries = []
    for setting in p.SETTINGS:
        directory = p.OUT / setting
        directory.mkdir(parents=True, exist_ok=True)
        rows = p.rows_for(setting)
        records = [cached[r['row_id']] for r in rows if r['row_id'] in cached]
        gold = {r['row_id']: r['reference_label'] for r in s.jsonl(p.DATA / setting / 'reference-labels.jsonl')}
        if not records:
            continue
        measured = metrics(np.array([r['prediction'] for r in records]),
                           np.array([gold[r['row_id']] for r in records]))
        summary = {
            'setting': setting, 'completed_at_utc': s.now(), 'n': len(rows),
            'complete': len(records) == len(rows), 'completed_rows': len(records),
            'unique_response_ids': len({r['response']['id'] for r in records}),
            'total_cost_cny': sum(r['cost_cny'] for r in records),
            'reference_metrics': measured,
            'usage': {k: sum(raw['usage'][k] for r in records for raw in p.all_responses(r)) for k in
                      ['prompt_tokens', 'completion_tokens', 'prompt_cache_hit_tokens', 'prompt_cache_miss_tokens']},
            'response_models': sorted({raw['model'] for r in records for raw in p.all_responses(r)}),
            'pricing_windows': {k: sum(r['pricing_window'] == k for r in records) for k in ['peak', 'off_peak']},
            'interpretation': 'Real cached answers for this full pool. Settings overlap; costs must not be '
                              'summed as new spending. Usage valuation, not provider invoice.',
        }
        s.save(directory / 'full-scan-summary.json', summary)
        summaries.append(summary)
    return summaries


def main():
    p.init()
    cache_dir = p.OUT / 'cache'; cache_dir.mkdir(exist_ok=True)
    cached = read_cache()
    phases = []
    allrows = {}
    for setting in ['natural/10k', 'natural/all-train']:
        rows = p.rows_for(setting)
        fresh = [r for r in rows if r['row_id'] not in allrows]
        phases.append((setting, fresh))
        allrows.update({r['row_id']: r for r in rows})
    assert len(allrows) == 49880
    for row_id, record in cached.items():
        row = allrows[row_id]
        assert record['request_hash'] == s.digest(p.request_for(row))
        assert record['content_hash'] == row['content_hash']
        assert s.inspect_response(p.label_response(record))['prediction'] == record['prediction']
    if len(cached) == len(allrows):
        summarize(cached)
        print('All49,880 exact toxic requests cached; no new API calls.', flush=True)
        return
    key = os.environ.get('DEEPSEEK_API_KEY') or getpass.getpass('DeepSeek API key (hidden): ')
    try:
        metadata = s.fetch_json('https://api.deepseek.com/models', key=key)
    except Exception as exc:
        s.save(p.OUT / 'preflight-failure.json', {'at_utc': s.now(), 'error_type': type(exc).__name__,
                                               'http_status': getattr(exc, 'code', None), 'credential_saved': False})
        raise RuntimeError('API model-list preflight failed; credential not saved.') from None
    assert any(r['id'] == 'deepseek-flash' for r in metadata['data'])
    s.save(p.OUT / 'api-preflight.json', {'checked_at_utc': s.now(), 'models': metadata, 'credential_saved': False})
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f')
    prior = sum(r['cost_cny'] for r in cached.values())
    reserved = sum(json.loads(path.read_text()).get('conservative_reservation_cny', 0)
                   for path in (p.OUT / 'errors').glob('*.json'))
    config = json.loads((p.OUT / 'oracle-config.json').read_text())
    ledger = {'new_requests': 0, 'http_failures': 0, 'parse_failures': 0,
              'known_new_cost_cny': 0., 'reserved_cny': reserved,
              'prior_successful_cost_cny': prior, 'reused_rows': len(cached)}
    stop = threading.Event(); lock = threading.Lock(); local = threading.local()
    start = time.perf_counter(); deadline = time.time() + 1800
    s.save(p.OUT / ('run-snapshot-' + stamp + '.json'), {
        'at_utc': s.now(), 'files': {name: p.sha(p.ROOT / name) for name in
                ['toxic_experiment.py', 'scan_toxic.py', 'curation_study.py', 'proxy_pilot.py']},
        'oracle_config_sha256': p.sha(p.OUT / 'oracle-config.json'),
        'plan_sha256': p.sha(p.OUT / 'plan.json'),
    })

    def process(row):
        payload = p.request_for(row); request_hash = s.digest(payload)
        allowance = (len(json.dumps(payload).encode()) + 512) * 2 / 1e6 + 8 * 8 / 1e6
        for attempt in range(2):
            with lock:
                if stop.is_set() or time.time() >= deadline:
                    stop.set(); return None
                if prior + ledger['known_new_cost_cny'] + ledger['reserved_cny'] + allowance > config['total_api_cap_cny']:
                    stop.set(); return None
                ledger['reserved_cny'] += allowance; ledger['new_requests'] += 1
            before, sent, status = time.perf_counter(), s.now(), None
            if not hasattr(local, 'session'):
                local.session = requests.Session()
            try:
                response = local.session.post(s.API, json=payload,
                           headers={'Authorization': 'Bearer ' + key},
                           timeout=(8, 30), allow_redirects=False)
                status = response.status_code
                if status != 200:
                    raise RuntimeError('Non-success HTTP status')
                raw = response.json()
            except (requests.RequestException, RuntimeError, ValueError) as exc:
                with lock:
                    ledger['http_failures'] += 1
                s.save(p.OUT / 'errors' / f'{stamp}-{request_hash}-{attempt}.json', {
                    'row_id': row['row_id'], 'attempt': attempt, 'sent_at_utc': sent,
                    'http_status': status, 'error_type': type(exc).__name__, 'billing': 'unknown',
                    'conservative_reservation_cny': allowance})
                if status in (400, 401, 402, 403, 404):
                    stop.set()
                if attempt == 0 and not stop.is_set():
                    time.sleep(1); continue
                return None
            record = {'row_id': row['row_id'], 'content_hash': row['content_hash'],
                      'request_hash': request_hash, 'sent_at_utc': sent,
                      'latency_seconds': time.perf_counter() - before, 'attempt': attempt,
                      'predicate_id': 'comment_is_toxic_v1', 'response': raw}
            path = cache_dir / (request_hash + '.json')
            s.save(path, record)
            try:
                cost, window = cost_for(raw)
                with lock:
                    ledger['known_new_cost_cny'] += cost; ledger['reserved_cny'] -= allowance
                record.update({'cost_cny': cost, 'pricing_window': window})
                s.save(path, record)
                record['prediction'] = s.inspect_response(raw)['prediction']
                s.save(path, record)
                return record
            except (ValueError, KeyError, TypeError):
                with lock:
                    ledger['parse_failures'] += 1
                stop.set(); return None

    # Check format and usage on five positives/five negatives; disagreement is retained,
    # never used to silently tune the prompt or choose which experiment to report.
    first_rows = p.rows_for('natural/10k')
    refs = {r['row_id']: r['reference_label'] for r in s.jsonl(p.DATA / 'natural/10k/reference-labels.jsonl')}
    smoke = sum(([r for r in first_rows if refs[r['row_id']] == value][:5] for value in [1, 0]), [])
    for row in smoke:
        if row['row_id'] in cached:
            continue
        record = process(row)
        if record is None:
            s.save(p.OUT / 'failed-smoke.json', {'at_utc': s.now(), 'ledger': ledger})
            raise RuntimeError('Toxic smoke failed; concurrent scan not started.')
        cached[row['row_id']] = record
    s.save(p.OUT / 'smoke-summary.json', {
        'at_utc': s.now(), 'n': 10, 'format_and_usage_checks': 'passed',
        'reference_metrics': metrics(np.array([cached[r['row_id']]['prediction'] for r in smoke]),
                                     np.array([refs[r['row_id']] for r in smoke])),
        'row_ids': [r['row_id'] for r in smoke],
        'interpretation': 'Selected engineering check, not representative quality evidence. Included in full-pool cost.'})
    print('Toxic smoke passed; starting full scans with128 workers.', flush=True)
    phase_results = []
    for setting, rows in phases:
        todo = [r for r in rows if r['row_id'] not in cached]
        phase_start = time.perf_counter(); before_calls = ledger['new_requests']
        with ThreadPoolExecutor(max_workers=config['concurrency']) as pool:
            futures = [pool.submit(process, row) for row in todo]
            for future in as_completed(futures):
                record = future.result()
                if record is not None:
                    cached[record['row_id']] = record
                    if len(cached) % 2500 == 0:
                        print('Cached', len(cached), '/49880; API CNY',
                              round(prior + ledger['known_new_cost_cny'], 4), flush=True)
        phase_results.append({'setting': setting, 'planned_missing_rows': len(todo),
                              'new_requests': ledger['new_requests'] - before_calls,
                              'wall_seconds': time.perf_counter() - phase_start})
        summaries = summarize(cached)
        s.save(p.OUT / ('live-invocation-' + stamp + '.json'), {
            'at_utc': s.now(), 'wall_seconds': time.perf_counter() - start, 'ledger': ledger,
            'phases': phase_results, 'complete': len(cached) == 49880,
            'interpretation': 'Scan phase timings exclude offline proxy replay. Shared/subset views do not have independent live latency.'})
        print('Phase', setting, 'complete; cached', len(cached), flush=True)
        if stop.is_set():
            break
    key = None
    print(json.dumps({'cached_rows': len(cached), 'complete': len(cached) == 49880,
                      'ledger': ledger, 'wall_seconds': time.perf_counter() - start}, indent=2), flush=True)
    if len(cached) != 49880:
        raise RuntimeError('Scan incomplete; saved responses retained for an explicit resume.')


if __name__ == '__main__':
    main()
