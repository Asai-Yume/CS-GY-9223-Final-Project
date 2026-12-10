#!/usr/bin/env python3
"""Build and scan the fixed 10k/1% DBpedia development pool. No LR/audit claims."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import getpass
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import threading
import time

import requests
import deepseek_smoke as s

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'artifacts' / 'dbpedia-film-10k-p001-v1'
POOL_ID = 'dbpedia-film-10k-p001-v1'
SEED = 20261207


def prepare():
    if (OUT / 'manifest.json').exists():
        print('Existing fixed pool reused.', flush=True)
        return
    sys.path.insert(0, '/private/tmp/de-pilot-libs')
    import pyarrow.parquet as pq
    source = ROOT / 'data' / 'dbpedia-train.parquet'
    table = pq.read_table(source)
    metadata = json.loads(table.schema.metadata[b'huggingface'])
    names = metadata['info']['features']['label']['names']
    assert names[12] == 'Film' and table.num_rows == 560000
    labels = table['label'].to_pylist()
    titles = table['title'].to_pylist()
    contents = table['content'].to_pylist()
    exclude = {r['row_id'] for r in s.jsonl(s.OUT / 'inputs.jsonl')}
    seen = {r['content_hash'] for r in s.jsonl(s.OUT / 'inputs.jsonl')}
    rng = random.Random(SEED)
    rows, gold, counts = [], [], {}
    for label in range(14):
        # 100 film + (7*762 + 6*761) negatives = 10,000.
        negatives = [x for x in range(14) if x != 12]
        wanted = 100 if label == 12 else 761 + int(negatives.index(label) < 7)
        indices = [i for i, value in enumerate(labels) if value == label]
        rng.shuffle(indices)
        selected = 0
        for i in indices:
            row_id = f'dbpedia14/train/{i}'
            text = f'Title: {titles[i]}\nDescription: {contents[i]}'
            content_hash = s.digest(text)
            if row_id in exclude or content_hash in seen:
                continue
            seen.add(content_hash)
            rows.append({'row_id': row_id, 'text': text, 'content_hash': content_hash})
            gold.append({'row_id': row_id, 'reference_label': int(label == 12),
                         'source_label': label, 'source_class': names[label]})
            selected += 1
            if selected == wanted:
                break
        assert selected == wanted
        counts[names[label]] = selected
    rng.shuffle(rows)
    assert len(rows) == 10000 and sum(x['reference_label'] for x in gold) == 100
    OUT.mkdir(parents=True, exist_ok=True)
    for name, data in [('inputs.jsonl', rows), ('reference-labels.jsonl', gold)]:
        (OUT / name).write_text(''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in data))
    s.save(OUT / 'oracle-config.json', {'request_config': s.CONFIG, 'system_prompt': s.SYSTEM,
           'predicate_id': s.META['predicate_id'], 'backend_documented': s.META['backend_documented_at_setup'],
           'currency': 'CNY', 'price_source': 'https://api-docs.deepseek.com/zh-cn/quick_start/pricing/',
           'off_peak_per_million': {'cache_hit': .02, 'cache_miss': 1, 'output': 4},
           'peak_multiplier': 2, 'concurrency': 64, 'api_working_budget_cny': 15})
    s.save(OUT / 'manifest.json', {'pool_id': POOL_ID, 'n': 10000, 'positives': 100,
           'prevalence': .01, 'split': 'train', 'seed': SEED, 'class_counts': counts,
           'sampling': 'Seeded random permutation within each class; fixed negative-class mixture; skip duplicate text and initial smoke examples.',
           'dataset': s.DATASET, 'source_url': 'https://huggingface.co/datasets/fancyzhx/dbpedia_14/resolve/refs%2Fconvert%2Fparquet/dbpedia_14/train/0000.parquet',
           'source_file_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
           'inputs_sha256': s.digest(rows), 'created_at_utc': s.now(),
           'reference_labels_excluded_from_model_input': True,
           'official_test_usage': 'Not accessed; cross-split duplicate check pending before confirmation.'})
    print('Prepared 10,000 unique train rows, 100 films, fixed negative mixture.', flush=True)


def run(deadline, workers):
    rows = s.jsonl(OUT / 'inputs.jsonl')
    gold = {r['row_id']: r['reference_label'] for r in s.jsonl(OUT / 'reference-labels.jsonl')}
    cache = OUT / 'cache'
    cache.mkdir(exist_ok=True)
    key = os.environ.get('DEEPSEEK_API_KEY') or getpass.getpass('DeepSeek API key (hidden): ')
    stop = threading.Event()
    lock = threading.Lock()
    local = threading.local()
    ledger = {'new_requests': 0, 'http_failures': 0, 'parse_failures': 0,
              'known_cost_cny': 0., 'reserved_cny': 0., 'local_cache_hits': 0}
    started = time.perf_counter()

    def process(row):
        payload = s.request_for(row)
        request_hash = s.digest(payload)
        path = cache / (request_hash+'.json')
        if path.exists():
            with lock:
                ledger['local_cache_hits'] += 1
            return json.loads(path.read_text())
        reservation = (len(json.dumps(payload).encode())+512)*2/1e6 + 8*8/1e6
        for attempt in range(2):
            with lock:
                if stop.is_set() or datetime.now(timezone.utc).timestamp() >= deadline:
                    return None
                if ledger['known_cost_cny']+ledger['reserved_cny']+reservation > 15:
                    stop.set()
                    return None
                ledger['reserved_cny'] += reservation
                ledger['new_requests'] += 1
            before, sent = time.perf_counter(), s.now()
            if not hasattr(local, 'session'):
                local.session = requests.Session()
            try:
                response = local.session.post(s.API, json=payload,
                    headers={'Authorization': 'Bearer '+key}, timeout=(8,25), allow_redirects=False)
                status = response.status_code
                if status != 200:
                    raise RuntimeError(f'HTTP {status}')
                raw = response.json()
            except (requests.RequestException, RuntimeError, ValueError) as exc:
                with lock:
                    ledger['http_failures'] += 1
                    # Keep this reservation: billing of failed requests is unknown.
                s.save(OUT / 'errors' / f'{request_hash}-{attempt}.json', {
                    'row_id': row['row_id'], 'attempt': attempt, 'sent_at_utc': sent,
                    'error_type': type(exc).__name__, 'http_status': locals().get('status'),
                    'billing': 'unknown', 'conservative_reservation_cny': reservation})
                if locals().get('status') in (401,402,403):
                    stop.set()
                if attempt == 0 and not stop.is_set():
                    time.sleep(1)
                    continue
                return None
            record = {'row_id': row['row_id'], 'content_hash': row['content_hash'],
                      'request_hash': request_hash, 'sent_at_utc': sent,
                      'latency_seconds': time.perf_counter()-before, 'attempt': attempt, 'response': raw}
            s.save(path, record)
            try:
                parsed = s.inspect_response(raw)
                created = datetime.fromtimestamp(raw['created'], timezone.utc)
                peak = created.weekday()<5 and (1<=created.hour<4 or 6<=created.hour<10)
                cost = (parsed['cache_hit_tokens']*.02+parsed['cache_miss_tokens']+parsed['output_tokens']*4)/1e6*(2 if peak else 1)
                record['cost_cny'] = cost
                record['pricing_window'] = 'peak' if peak else 'off_peak'
                record['prediction'] = parsed['prediction']
                s.save(path, record)
                with lock:
                    ledger['known_cost_cny'] += cost
                    ledger['reserved_cny'] -= reservation
                return record
            except (ValueError,KeyError,TypeError):
                with lock:
                    ledger['parse_failures'] += 1
                return None
        return None

    # Check this pool's first few requests, including one film, before full concurrency.
    precheck = [next(r for r in rows if gold[r['row_id']]==1)] + [r for r in rows if gold[r['row_id']]==0][:4]
    results = [process(row) for row in precheck]
    if any(r is None for r in results):
        raise RuntimeError('Initial five-row check failed; full pool not started')
    print('First five pool requests passed; starting concurrent full scan.', flush=True)
    used = {r['row_id'] for r in precheck}
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(process, row) for row in rows if row['row_id'] not in used]
        for future in as_completed(futures):
            value = future.result()
            if value is not None:
                results.append(value)
            if len(results)%500 == 0 and value is not None:
                print(f"Completed {len(results)}/10000; known API cost CNY {ledger['known_cost_cny']:.4f}", flush=True)
    key = None
    counts = {'tp':0,'fp':0,'tn':0,'fn':0}
    usage = {'prompt_tokens':0,'completion_tokens':0,'prompt_cache_hit_tokens':0,'prompt_cache_miss_tokens':0}
    predictions=[]
    for record in results:
        pred=record['prediction']; ref=gold[record['row_id']]
        counts[{(1,1):'tp',(0,1):'fp',(0,0):'tn',(1,0):'fn'}[(ref,pred)]]+=1
        for field in usage:
            usage[field]+=record['response']['usage'][field]
        predictions.append({'row_id':record['row_id'],'reference_label':ref,'prediction':pred,
            'request_id':record['response']['id'],'cost_cny':record['cost_cny'],
            'pricing_window':record['pricing_window']})
    tp,fp,tn,fn=(counts[k] for k in ('tp','fp','tn','fn'))
    ratio=lambda a,b:a/b if b else None
    summary={'pool_id':POOL_ID,'complete':len(results)==10000,'completed_rows':len(results),
        'missing_rows':10000-len(results),'wall_seconds':time.perf_counter()-started,'concurrency':workers,
        'completed_at_utc':s.now(),'ledger_this_invocation':ledger,'usage':usage,'confusion_matrix':counts,
        'precision':ratio(tp,tp+fp),'recall':ratio(tp,tp+fn),'f1':ratio(2*tp,2*tp+fp+fn),'fpr':ratio(fp,fp+tn),
        'unique_response_ids':len({r['response']['id'] for r in results}),
        'total_known_cached_cost_cny':sum(r['cost_cny'] for r in results),
        'pricing_windows':{w:sum(r['pricing_window']==w for r in results) for w in ['off_peak','peak']},
        'interpretation':'Full DeepSeek baseline on one development pool. No proxy/audit/Jev comparison yet; no global quality or payoff claim.',
        'pricing_note':'CNY list-price valuation from response-created timestamps; not invoice. Run date Dec 7 2026 is not a Chinese public holiday.'}
    s.save(OUT/'full-scan-summary.json',summary)
    (OUT/'predictions.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in predictions))
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('command',choices=['prepare','run'])
    p.add_argument('--workers',type=int,default=64)
    p.add_argument('--deadline',default='2026-12-07T01:00:25+00:00')
    args=p.parse_args()
    if args.command=='prepare':prepare()
    else:run(datetime.fromisoformat(args.deadline).timestamp(),args.workers)
