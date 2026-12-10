"""Controlled1%->0.1% replay: preserve N and99.1% of rows, query450 new negatives."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import getpass
import hashlib
import json
import random
import threading
import time
import urllib.error

import numpy as np

import deepseek_smoke as s
import fresh_query_evaluate as evaluator
from curation_prepare import canonical, title_of, encode, REVISION, write_rows
from evaluate_scale_query import load_pool, local_cost_sensitivity
from fresh_query_scan import ROOT
from proxy_pilot import metrics
from scale_query import DEST as PARENT, cost_for

DEST = ROOT / 'artifacts/dbpedia-rarity-10k-50k-p0001-v1'
SMALL, LARGE = DEST / '10k', DEST / '50k'
POOL_SEED = 2026120806
WORKERS = 128
NEW_BUDGET_CNY = 1.


def prepare():
    if (DEST / 'prepared.json').exists():
        print('Existing rarity pools reused; no resampling.', flush=True)
        return
    DEST.mkdir(parents=True, exist_ok=True)
    parent = {name: s.jsonl(PARENT / name / 'inputs.jsonl') for name in ['10k', '50k']}
    labels = {r['row_id']: r for r in s.jsonl(PARENT / '50k/reference-labels.jsonl')}
    rng = random.Random(POOL_SEED)
    positives_small = [r['row_id'] for r in parent['10k'] if labels[r['row_id']]['reference_label']]
    keep_small = set(rng.sample(positives_small, 10))
    outside = [r['row_id'] for r in parent['50k'] if labels[r['row_id']]['reference_label'] and r['row_id'] not in positives_small]
    keep_large = keep_small | set(rng.sample(outside, 40))
    plan = json.loads((PARENT / 'plan.json').read_text())
    plan.update({'created_at_utc': s.now(), 'status': 'fixed before rarity-policy evaluation; most oracle cache already exists',
                 'reference_prevalence': .001, 'selection_seeds': {'replacement_seed': POOL_SEED},
                 'pool_design': 'Controlled change from the prior1% pools:retain all negatives and fixed random10/50 films;replace90/450 removed film slots with new negative records. Preserve remaining row order. Nested10k remains a subset of50k.',
                 'split_reason': 'Same train source and per-negative-class mixture as1% comparator; preserve99.1% records at each N.',
                 'interpretation': 'Dependent prevalence sensitivity, not independent fresh-data confirmation. Prior1% outcomes were known; no rare-policy outcomes used to tune or select this pool.',
                 'new_negative_exclusion': 'Exclude all90,100 previously used IDs /normalized texts /titles; retain intended overlap with prior1% pools.',
                 'api_working_budget_cny': NEW_BUDGET_CNY, 'expected_new_off_peak_api_cost_cny': .081,
                 'expected_new_unique_labels': 450, 'latency': 'Only supplemental450 scan has new live latency; full-pool and policy costs are cache replay, not live latency.',
                 'full_oracle_feasibility': 'Reference precision/recall targets remain90% each even if the oracle itself fails; report reference and oracle-relative quality separately. No oracle replacement or threshold retuning.',
                 'selection_visibility': 'Pool builder uses dataset classes only; no DeepSeek response content is read for choosing replacements. Samplers reveal only queried labels.'})
    s.save(DEST / 'plan.json', plan)
    s.save(DEST / 'selected-candidate-snapshot.json', plan['candidate'])
    oracle = json.loads((PARENT / 'oracle-config.json').read_text())
    oracle.update({'checked_date': '2026-12-08', 'concurrency': WORKERS, 'api_working_budget_cny': NEW_BUDGET_CNY,
                   'new_api_working_budget_cny': NEW_BUDGET_CNY,
                   'price_source': 'https://api-docs.deepseek.com/zh-cn/quick_start/pricing/',
                   'cache_scope': 'Reuse49,550 exact request responses from prior1%50k;450 new negatives only. Same documented backend/model alias/prompt/decoding.'})
    s.save(DEST / 'oracle-config.json', oracle)
    parent_manifest = json.loads((PARENT / '50k/manifest.json').read_text())
    prior_paths = [ROOT / p for p in parent_manifest['exclusions']] + [PARENT / '50k/inputs.jsonl']
    prior = [r for p in prior_paths for r in s.jsonl(p)]
    assert len(prior) == 90100
    seen_id = {r['row_id'] for r in prior}; seen_text = {canonical(r['text']) for r in prior}
    seen_title = {title_of(r['text']) for r in prior}
    import pyarrow.parquet as pq
    source = ROOT / 'data/dbpedia-train.parquet'
    assert hashlib.sha256(source.read_bytes()).hexdigest() == parent_manifest['source_sha256']
    table = pq.read_table(source); raw = table.to_pydict()
    names = json.loads(table.schema.metadata[b'huggingface'])['info']['features']['label']['names']
    negative_classes = [i for i in range(14) if i != 12]
    old_counts = {name: Counter(labels[r['row_id']]['source_label'] for r in rows) for name, rows in parent.items()}
    additions = []; small_additions = []; new_labels = []
    for label in negative_classes:
        j = negative_classes.index(label)
        wanted = 49950 // 13 + int(j < 49950 % 13) - old_counts['50k'][label]
        small_wanted = 9990 // 13 + int(j < 9990 % 13) - old_counts['10k'][label]
        indices = [i for i, value in enumerate(raw['label']) if value == label]; rng.shuffle(indices)
        accepted = []
        for i in indices:
            row_id = f'dbpedia14/train/{i}'
            text = f"Title: {raw['title'][i]}\nDescription: {raw['content'][i]}"
            norm, title = canonical(text), title_of(text)
            if row_id in seen_id or norm in seen_text or title in seen_title:
                continue
            seen_id.add(row_id); seen_text.add(norm); seen_title.add(title)
            row = {'row_id': row_id, 'text': text, 'content_hash': s.digest(text)}
            accepted.append(row)
            new_labels.append({'row_id': row_id, 'reference_label': 0, 'source_label': label, 'source_class': names[label]})
            if len(accepted) == wanted:
                break
        assert len(accepted) == wanted >= small_wanted
        additions.extend(accepted); small_additions.extend(rng.sample(accepted, small_wanted))
    assert len(additions) == 450 and len(small_additions) == 90
    labels.update({r['row_id']: r for r in new_labels})
    write_rows(DEST / 'new-inputs.jsonl', additions)
    write_rows(DEST / 'new-reference-labels.jsonl', new_labels)
    all_rows = {}
    for directory, old, keep, extra in [(SMALL, parent['10k'], keep_small, small_additions),
                                        (LARGE, parent['50k'], keep_large, additions)]:
        directory.mkdir(exist_ok=True); extra = extra.copy(); rng.shuffle(extra); replacements = iter(extra)
        rows = [next(replacements) if labels[r['row_id']]['reference_label'] and r['row_id'] not in keep else r for r in old]
        gold = [labels[r['row_id']] for r in rows]
        n = len(rows); assert sum(r['reference_label'] for r in gold) == n // 1000
        assert sum(a != b for a, b in zip(old, rows)) == n * 9 // 1000
        all_rows[directory.name] = rows
        write_rows(directory / 'inputs.jsonl', rows); write_rows(directory / 'reference-labels.jsonl', gold)
        s.save(directory / 'plan.json', {**plan, 'pool_n': n})
        s.save(directory / 'manifest.json', {
            'n': n, 'positives': n // 1000, 'prevalence': .001, 'split': 'train', 'dataset': s.DATASET,
            'inputs_sha256': s.digest(rows), 'source_sha256': parent_manifest['source_sha256'],
            'source_url': parent_manifest['source_url'], 'replaces_pool': str((PARENT / directory.name).relative_to(ROOT)),
            'class_counts': dict(Counter(r['source_class'] for r in gold)),
            'same_position_same_record_count': n - len(extra), 'new_negative_rows': len(extra),
            'new_negative_exclusions': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in prior_paths},
            'new_negative_exclusion_rows': len(prior), 'nested_control': directory == SMALL,
            'independent_confirmation': False, 'reference_labels_excluded_from_model_input': True})
    assert {r['row_id'] for r in all_rows['10k']} < {r['row_id'] for r in all_rows['50k']}
    new_ids = {r['row_id'] for r in additions}; index = []
    for row in all_rows['50k']:
        request_hash = s.digest(s.request_for(row)); new = row['row_id'] in new_ids
        path = (DEST / 'cache' if new else PARENT / '50k/cache') / (request_hash + '.json')
        index.append({'row_id': row['row_id'], 'cache_path': str(path.relative_to(ROOT)), 'new_label': new,
                      'frozen_existing_response_sha256': None if new else hashlib.sha256(path.read_bytes()).hexdigest()})
    write_rows(DEST / 'cache-index.jsonl', index)
    s.save(DEST / 'prepared.json', {'created_at_utc': s.now(), 'large_n': 50000, 'small_n': 10000,
                                  'reference_positives': {'10k': 10, '50k': 50}, 'new_unique_rows': 450,
                                  'reused_labels': 49550, 'prior_rows_excluded_for_new_negatives': 90100})
    print('Prepared controlled0.1% pools:10k/10 films,50k/50 films;450 new negative labels needed.', flush=True)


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
        print('Embeddings', directory.name, json.dumps(meta), flush=True)


def freeze():
    files = [ROOT / name for name in ['rarity_query.py', 'evaluate_scale_query.py', 'fresh_query_evaluate.py',
             'curation_study.py', 'proxy_pilot.py', 'deepseek_smoke.py', 'curation_prepare.py', 'scale_query.py']]
    files += [DEST / name for name in ['plan.json', 'selected-candidate-snapshot.json', 'oracle-config.json',
              'new-inputs.jsonl', 'new-reference-labels.jsonl', 'cache-index.jsonl']]
    for directory in [SMALL, LARGE]:
        files += [directory / name for name in ['plan.json', 'manifest.json', 'inputs.jsonl', 'reference-labels.jsonl',
                                               'embeddings.npy', 'embedding-config.json']]
    hashes = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    path = DEST / 'frozen-before-evaluation.json'
    if path.exists():
        assert json.loads(path.read_text())['files'] == hashes
    else:
        s.save(path, {'created_at_utc': s.now(), 'prior1pct_outcomes_known': True,
                      'rare_policy_outcomes_not_evaluated_yet': True, 'files': hashes})
    print('Protocol/source/inputs/embeddings frozen before rare-policy evaluation.', flush=True)


def check_frozen():
    for name, digest in json.loads((DEST / 'frozen-before-evaluation.json').read_text())['files'].items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, name


def read_cache():
    cached = {}
    for item in s.jsonl(DEST / 'cache-index.jsonl'):
        path = ROOT / item['cache_path']; data = path.read_bytes()
        if not item['new_label']:
            assert hashlib.sha256(data).hexdigest() == item['frozen_existing_response_sha256']
        r = json.loads(data); assert r['row_id'] == item['row_id']
        assert s.inspect_response(r['response'])['prediction'] == r['prediction']
        cached[r['row_id']] = r
    assert len(cached) == 50000 and len({r['response']['id'] for r in cached.values()}) == 50000
    return cached


def full_summary(directory, cache):
    rows, _, oracle, gold, costs = load_pool(directory, cache)
    chosen = [cache[r['row_id']] for r in rows]; m = metrics(oracle, gold)
    summary = {'n': len(rows), 'complete': True, 'completed_rows': len(rows), 'missing_rows': 0,
               'unique_response_ids': len(chosen), 'oracle_positives': int(oracle.sum()),
               'reference_positives': int(gold.sum()), 'total_known_cached_cost_cny': float(costs.sum()),
               'confusion_matrix': {key: m[key] for key in ['tp', 'fp', 'tn', 'fn']},
               **{key: m[key] for key in ['precision', 'recall', 'f1', 'fpr']},
               'reference_quality_feasible': m['precision'] >= .9 and m['recall'] >= .9,
               'usage': {key: sum(r['response']['usage'][key] for r in chosen) for key in ['prompt_tokens', 'completion_tokens', 'prompt_cache_hit_tokens', 'prompt_cache_miss_tokens']},
               'response_models': sorted({r['response']['model'] for r in chosen}),
               'full_pool_live_scan_this_revision': False, 'new_labels_in_pool': 90 if directory == SMALL else 450,
               'reused_labels_in_pool': 9910 if directory == SMALL else 49550,
               'interpretation': 'Logical full-scan baseline from exact-request cached real responses plus new negatives;not a new50k live scan. Dataset-reference and oracle-relative quality are separate.'}
    s.save(directory / 'full-scan-summary.json', summary)
    write_rows(directory / 'predictions.jsonl', [{'row_id': row['row_id'], 'prediction': int(y),
               'reference_label': int(g), 'cost_cny': float(c), 'request_id': cache[row['row_id']]['response']['id']}
               for row, y, g, c in zip(rows, oracle, gold, costs)])
    return summary


def evaluate():
    check_frozen(); cache = read_cache()
    old_out, old_load = evaluator.OUT, evaluator.load
    try:
        for directory in [SMALL, LARGE]:
            full = full_summary(directory, cache)
            print('Full oracle reference quality', directory.name, json.dumps(full['confusion_matrix']),
                  'precision', full['precision'], 'recall', full['recall'], flush=True)
            evaluator.OUT = directory
            evaluator.load = lambda directory=directory: load_pool(directory, cache)
            evaluator.main()
            local_cost_sensitivity(directory, load_pool(directory, cache)[4])
    finally:
        evaluator.OUT, evaluator.load = old_out, old_load
    print('Completed fixed0.1% replay;840 policies; no new API calls during evaluation.', flush=True)


def scan():
    check_frozen()
    rows = s.jsonl(DEST / 'new-inputs.jsonl'); assert len(rows) == 450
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
        print('All450 supplemental labels cached; no API calls.', flush=True)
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
              'reused_supplemental_responses': len(old), 'reused_parent_responses': 49550}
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
    summary = {'created_at_utc': s.now(), 'complete': len(old) == 450, 'completed_rows': len(old),
               'wall_seconds': time.perf_counter() - started, 'ledger_this_invocation': ledger,
               'new_calls_scope': 'Supplemental450 negative records only; no duplicate parent calls.'}
    s.save(DEST / ('live-invocation-' + stamp + '.json'), summary)
    s.save(DEST / 'supplemental-scan-summary.json', summary)
    print(json.dumps(summary, indent=2), flush=True)
    assert summary['complete'], 'Partial supplemental scan retained; resume only missing rows.'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['prepare', 'embed', 'freeze', 'scan', 'evaluate'])
    globals()[parser.parse_args().command]()
