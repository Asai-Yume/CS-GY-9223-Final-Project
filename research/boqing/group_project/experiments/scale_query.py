"""Frozen 50k/1% scale study with a prespecified nested 10k control."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import getpass
import hashlib
import json
from pathlib import Path
import random
import sys
import threading
import time

sys.path.insert(0, '/private/tmp/de-pilot-libs')
import numpy as np
import requests

import deepseek_smoke as s
from curation_prepare import EVAL, REVISION, canonical, title_of, encode, write_rows
from fresh_query_scan import ROOT, DEV, OUT as FRESH, SEEDS
from proxy_pilot import metrics

DEST = ROOT / 'artifacts/dbpedia-scale-10k-50k-p001-v1'
LARGE = DEST / '50k'
SMALL = DEST / '10k'
POOL_SEED = 2026120804
SUBSET_SEED = 2026120805
WORKERS = 128
BUDGET_CNY = 15


def prepare():
    if (DEST / 'prepared.json').exists():
        print('Existing frozen scale-study pools reused.', flush=True)
        return
    for p in [DEST, LARGE, SMALL]:
        p.mkdir(parents=True, exist_ok=True)
    candidate_path = DEV / 'confidence-routing-2026-12-08/next-confirmation-candidate.json'
    candidate = json.loads(candidate_path.read_text())
    assert candidate['threshold'] == .03 and candidate['training_budget'] == 1000 and candidate['LR_C'] == 10
    common = {
        'created_at_utc': s.now(), 'status': 'frozen before new pool outcomes', 'candidate': candidate,
        'methods': ['random', 'nearest_neighbor'], 'model_seeds': SEEDS,
        'training': {'budget': 1000, 'initial': 100, 'batch_size': 10, 'random_exploration': .2,
                     'C': 10, 'class_weight': 'balanced', 'solver': 'lbfgs', 'max_iter': 1000},
        'execution_policies': ['direct_proxy_at_score_0.5', 'score_routing_at_0.03'],
        'primary_candidate': 'nearest_neighbor/score_routing',
        'comparators': ['full_scan', 'random/direct_proxy', 'random/score_routing', 'nearest_neighbor/direct_proxy'],
        'audit': 'Unchanged curation_study.audit_output;5/20/50/80/100% checkpoints; targets .9/.9; alpha=.005 per two-sided interval.',
        'primary_summary': '5 model seeds x20 audit draws; audit_seed=900000+model_seed*100+replicate(0..19); all runs retained.',
        'additional_diagnostic': 'Original model_seed audit draw,5 runs/policy, reported separately.',
        'no_tuning_on_new_pools': True, 'quality_targets': {'precision': .9, 'recall': .9},
        'pool_design': 'New50k/1% from unused train rows, plus prespecified nested10k/1% control from the same source. Nested pools are dependent, not two independent confirmations.',
        'split_reason': 'The remaining untouched official-test negatives cannot supply a disjoint50k/1% pool; matched train-source10k control avoids conflating source split with N.',
        'selection_seeds': {'50k': POOL_SEED, '10k_nested': SUBSET_SEED},
        'cold_warm_compute': 'Record pinned-model embedding time separately for each N. Cold includes embeddings; warm reuses existing vectors. Local monetary rate unmeasured; report API margin and active-compute break-even rate, not an actual total-cost invoice.',
        'latency': 'Only50k full-scan live latency measured; replay and nested10k cost are not live policy latency.',
        'api_working_budget_cny': BUDGET_CNY, 'expected_off_peak_api_cost_cny': 9,
        'label_visibility': 'Reference classes construct fixed prevalence and evaluate only. Sampler accesses queried oracle labels only; classifier fits selected labels. API sees text+predicate.',
    }
    s.save(DEST / 'plan.json', common)
    s.save(DEST / 'selected-candidate-snapshot.json', candidate)
    import pyarrow.parquet as pq
    source = ROOT / 'data/dbpedia-train.parquet'
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    assert source_hash == '0640e4664a99cc94c47db1d7b2e01c14455d5bbecb8183ad1f93bde59f3f28ee'
    table = pq.read_table(source)
    names = json.loads(table.schema.metadata[b'huggingface'])['info']['features']['label']['names']
    assert table.num_rows == 560000 and names[12] == 'Film'
    raw = table.to_pydict()
    exclusions = [DEV / 'inputs.jsonl', s.OUT / 'inputs.jsonl', EVAL / 'inputs.jsonl', FRESH / 'inputs.jsonl']
    prior = [r for p in exclusions for r in s.jsonl(p)]
    seen_ids = {r['row_id'] for r in prior}; seen_text = {canonical(r['text']) for r in prior}
    seen_title = {title_of(r['text']) for r in prior}
    negatives = [i for i in range(14) if i != 12]
    rng = random.Random(POOL_SEED); nested_rng = random.Random(SUBSET_SEED)
    rows = []; labels = []; subset_ids = set(); counts = {}; skipped = 0
    for label in range(14):
        wanted = 500 if label == 12 else 49500 // 13 + int(negatives.index(label) < 49500 % 13)
        small_wanted = 100 if label == 12 else 9900 // 13 + int(negatives.index(label) < 9900 % 13)
        indices = [i for i, value in enumerate(raw['label']) if value == label]
        rng.shuffle(indices); accepted = []
        for i in indices:
            row_id = f'dbpedia14/train/{i}'
            text = f"Title: {raw['title'][i]}\nDescription: {raw['content'][i]}"
            norm, title = canonical(text), title_of(text)
            if row_id in seen_ids or norm in seen_text or title in seen_title:
                skipped += 1
                continue
            seen_ids.add(row_id); seen_text.add(norm); seen_title.add(title)
            rows.append({'row_id': row_id, 'text': text, 'content_hash': s.digest(text)})
            labels.append({'row_id': row_id, 'reference_label': int(label == 12), 'source_label': label, 'source_class': names[label]})
            accepted.append(row_id)
            if len(accepted) == wanted:
                break
        assert len(accepted) == wanted
        nested_rng.shuffle(accepted); subset_ids.update(accepted[:small_wanted])
        counts[names[label]] = wanted
    rng.shuffle(rows)
    small_rows = [r for r in rows if r['row_id'] in subset_ids]; nested_rng.shuffle(small_rows)
    small_labels = [r for r in labels if r['row_id'] in subset_ids]
    assert len(rows) == 50000 and len(small_rows) == 10000
    assert sum(r['reference_label'] for r in labels) == 500 and sum(r['reference_label'] for r in small_labels) == 100
    common_manifest = {
        'created_at_utc': s.now(), 'dataset': s.DATASET, 'split': 'train', 'prevalence': .01,
        'source_sha256': source_hash,
        'source_url': 'https://huggingface.co/datasets/fancyzhx/dbpedia_14/resolve/refs%2Fconvert%2Fparquet/dbpedia_14/train/0000.parquet',
        'exclusions': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in exclusions},
        'excluded_previous_rows': len(prior), 'duplicate_rule': 'Row ID OR NFKC/case/whitespace-normalized full text OR title; also deduplicate within50k.',
        'reference_labels_excluded_from_model_input': True,
    }
    for directory, data, gold in [(LARGE, rows, labels), (SMALL, small_rows, small_labels)]:
        n = len(data)
        write_rows(directory / 'inputs.jsonl', data); write_rows(directory / 'reference-labels.jsonl', gold)
        s.save(directory / 'manifest.json', {**common_manifest, 'n': n, 'positives': n // 100,
               'pool_id': directory.parent.name + '/' + directory.name, 'inputs_sha256': s.digest(data),
               'nested_control': n == 10000, 'parent_pool': '../50k' if n == 10000 else None,
               'class_counts': {name: sum(r['source_class'] == name for r in gold) for name in names},
               'skipped_50k_duplicate_candidates': skipped})
        s.save(directory / 'plan.json', {**common, 'pool_n': n})
    oracle = json.loads((FRESH / 'oracle-config.json').read_text())
    oracle.update({'checked_date': '2026-12-08', 'concurrency': WORKERS, 'api_working_budget_cny': BUDGET_CNY})
    s.save(DEST / 'oracle-config.json', oracle)
    s.save(DEST / 'prepared.json', {'prepared_at_utc': s.now(), 'large_n': 50000, 'nested_n': 10000,
           'prior_rows_excluded': len(prior), 'class_mixture_fixed': True})
    print('Prepared50k/500 Film and nested10k/100 Film; excluded all prior40,100 rows and normalized duplicates.', flush=True)


def embed():
    for directory in [SMALL, LARGE]:
        rows = s.jsonl(directory / 'inputs.jsonl')
        if (directory / 'embeddings.npy').exists():
            assert json.loads((directory / 'embedding-config.json').read_text())['inputs_sha256'] == s.digest(rows)
            continue
        vectors, meta = encode([r['text'] for r in rows])
        assert vectors.shape == (len(rows), 384) and np.isfinite(vectors).all()
        np.save(directory / 'embeddings.npy', vectors)
        meta.update({'model': 'sentence-transformers/all-MiniLM-L6-v2', 'revision': REVISION,
                     'inputs_sha256': s.digest(rows), 'n': len(rows), 'local_compute_cost_cny': None})
        s.save(directory / 'embedding-config.json', meta)
        print('Embedding timing', directory.name, json.dumps(meta), flush=True)


def cost_for(response):
    parsed = response['usage']
    created = datetime.fromtimestamp(response['created'], timezone.utc)
    peak = created.weekday() < 5 and (1 <= created.hour < 4 or 6 <= created.hour < 10)
    cost = (parsed['prompt_cache_hit_tokens'] * .02 + parsed['prompt_cache_miss_tokens'] + parsed['completion_tokens'] * 4) / 1e6 * (2 if peak else 1)
    return cost, 'peak' if peak else 'off_peak'


def summarize(directory, cache_records, live=None):
    rows = s.jsonl(directory / 'inputs.jsonl')
    gold = {r['row_id']: r['reference_label'] for r in s.jsonl(directory / 'reference-labels.jsonl')}
    selected = [cache_records[r['row_id']] for r in rows if r['row_id'] in cache_records and 'prediction' in cache_records[r['row_id']]]
    predictions = np.array([r['prediction'] for r in selected]); reference = np.array([gold[r['row_id']] for r in selected])
    measured = metrics(predictions, reference)
    summary = {'pool_id': directory.parent.name + '/' + directory.name, 'n': len(rows),
               'complete': len(selected) == len(rows), 'completed_rows': len(selected), 'missing_rows': len(rows) - len(selected),
               'unique_response_ids': len({r['response']['id'] for r in selected}),
               'total_known_cached_cost_cny': sum(r['cost_cny'] for r in selected),
               'usage': {name: sum(r['response']['usage'][name] for r in selected) for name in ['prompt_tokens', 'completion_tokens', 'prompt_cache_hit_tokens', 'prompt_cache_miss_tokens']},
               'confusion_matrix': {k: measured[k] for k in ['tp', 'fp', 'tn', 'fn']},
               **{k: measured[k] for k in ['precision', 'recall', 'f1', 'fpr']},
               'response_models': sorted({r['response']['model'] for r in selected}),
               'pricing_windows': {w: sum(r['pricing_window'] == w for r in selected) for w in ['peak', 'off_peak']},
               'completed_at_utc': s.now(), 'nested_cache_view': directory == SMALL,
               'pricing_note': 'CNY usage valuation at response timestamps using official Dec8 rates; not invoice. Failed-request billing unknown.',
               'interpretation': 'Full oracle baseline;10k is a prespecified subset of the single real50k scan, not an additional scan or independent replication.'}
    if live:
        summary.update(live)
    s.save(directory / 'full-scan-summary.json', summary)
    write_rows(directory / 'predictions.jsonl', [{'row_id': r['row_id'], 'prediction': r['prediction'],
               'reference_label': gold[r['row_id']], 'cost_cny': r['cost_cny'], 'request_id': r['response']['id']} for r in selected])
    return summary


def scan():
    rows = s.jsonl(LARGE / 'inputs.jsonl')
    config = json.loads((DEST / 'oracle-config.json').read_text())
    assert config['request_config'] == s.CONFIG and config['system_prompt'] == s.SYSTEM
    cache_dir = LARGE / 'cache'; cache_dir.mkdir(exist_ok=True)
    old = {r['row_id']: r for p in cache_dir.glob('*.json') for r in [json.loads(p.read_text())]}
    for r in old.values():
        if 'prediction' not in r:
            raise RuntimeError('Cached billable response requires inspection; it will not be silently retried.')
    missing = [r for r in rows if r['row_id'] not in old]
    if not missing:
        summarize(SMALL, old)
        print('All50k responses already cached; no API calls.', flush=True)
        return
    key = getpass.getpass('DeepSeek API key (hidden): ')
    metadata = s.fetch_json('https://api.deepseek.com/models', key=key)
    assert any(r['id'] == 'deepseek-flash' for r in metadata['data'])
    s.save(DEST / 'api-preflight.json', {'checked_at_utc': s.now(), 'models': metadata, 'credential_saved': False})
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f')
    old_failed = sum(json.loads(p.read_text()).get('conservative_reservation_cny', 0.) for p in (LARGE / 'errors').glob('*.json'))
    prior_cost = sum(r['cost_cny'] for r in old.values())
    ledger = {'new_requests': 0, 'http_failures': 0, 'parse_failures': 0, 'known_new_cost_cny': 0.,
              'reserved_cny': old_failed, 'prior_successful_cost_cny': prior_cost, 'reused_rows': len(old)}
    stop = threading.Event(); lock = threading.Lock(); local = threading.local()
    started = time.perf_counter(); deadline = time.time() + 1800

    def process(row):
        payload = s.request_for(row); request_hash = s.digest(payload)
        reservation = (len(json.dumps(payload).encode()) + 512) * 2 / 1e6 + 8 * 8 / 1e6
        for attempt in range(2):
            with lock:
                if stop.is_set() or time.time() >= deadline:
                    return None
                if prior_cost + ledger['known_new_cost_cny'] + ledger['reserved_cny'] + reservation > BUDGET_CNY:
                    stop.set(); return None
                ledger['reserved_cny'] += reservation; ledger['new_requests'] += 1
            sent, before, status = s.now(), time.perf_counter(), None
            if not hasattr(local, 'session'):
                local.session = requests.Session()
            try:
                response = local.session.post(s.API, json=payload, headers={'Authorization': 'Bearer ' + key}, timeout=(8, 30), allow_redirects=False)
                status = response.status_code
                if status != 200:
                    raise RuntimeError('Non-success HTTP status')
                raw = response.json()
            except (requests.RequestException, RuntimeError, ValueError) as exc:
                with lock:
                    ledger['http_failures'] += 1
                s.save(LARGE / 'errors' / f'{stamp}-{request_hash}-{attempt}.json', {'row_id': row['row_id'], 'attempt': attempt,
                       'sent_at_utc': sent, 'http_status': status, 'error_type': type(exc).__name__, 'billing': 'unknown',
                       'conservative_reservation_cny': reservation})
                if status in (400, 401, 402, 403, 404):
                    stop.set()
                if attempt == 0 and not stop.is_set():
                    time.sleep(1); continue
                return None
            record = {'row_id': row['row_id'], 'content_hash': row['content_hash'], 'request_hash': request_hash,
                      'sent_at_utc': sent, 'latency_seconds': time.perf_counter() - before, 'attempt': attempt, 'response': raw}
            path = cache_dir / (request_hash + '.json'); s.save(path, record)
            try:
                cost, window = cost_for(raw)
                with lock:
                    ledger['known_new_cost_cny'] += cost; ledger['reserved_cny'] -= reservation
                record.update({'cost_cny': cost, 'pricing_window': window})
                s.save(path, record)
                record['prediction'] = s.inspect_response(raw)['prediction']; s.save(path, record)
                return record
            except (ValueError, KeyError, TypeError):
                with lock:
                    ledger['parse_failures'] += 1
                stop.set(); return None

    initial = missing[:5]
    for row in initial:
        r = process(row)
        if r is None:
            s.save(DEST / 'failed-precheck.json', {'ledger': ledger, 'created_at_utc': s.now()})
            raise RuntimeError('Precheck failed; concurrent scan not started.')
        old[r['row_id']] = r
    print('First five requests passed; scanning remaining50k with128 workers.', flush=True)
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = [pool.submit(process, row) for row in missing[5:]]
        for future in as_completed(futures):
            record = future.result()
            if record is not None:
                old[record['row_id']] = record
                if len(old) % 2500 == 0:
                    print(f"Completed {len(old)}/50000; successful API CNY {prior_cost + ledger['known_new_cost_cny']:.4f}", flush=True)
    key = None
    live = {'concurrency': WORKERS, 'wall_seconds': time.perf_counter() - started, 'ledger_this_invocation': ledger}
    summary = summarize(LARGE, old, live); summarize(SMALL, old)
    s.save(DEST / ('live-invocation-' + stamp + '.json'), live)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['prepare', 'embed', 'scan'])
    {'prepare': prepare, 'embed': embed, 'scan': scan}[parser.parse_args().command]()
