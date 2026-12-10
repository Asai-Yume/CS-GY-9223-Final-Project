"""Prepare and scan one fresh 10k/1% query after freezing the chosen LR policy."""
import argparse
from datetime import datetime, timezone
import getpass
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

sys.path.insert(0, '/private/tmp/de-pilot-libs')
import numpy as np

import deepseek_smoke as s
import pilot_scan as pilot
from curation_prepare import EVAL, REVISION, canonical, title_of, encode, write_rows

ROOT = Path(__file__).resolve().parent
DEV = pilot.OUT
OUT = ROOT / 'artifacts/dbpedia-film-fresh-10k-p001-v1'
SEEDS = [11, 23, 37, 53, 71]
THRESHOLD = .03
POOL_SEED = 2026120803


def prepare():
    OUT.mkdir(exist_ok=True)
    candidate = DEV / 'confidence-routing-2026-12-08/next-confirmation-candidate.json'
    chosen = json.loads(candidate.read_text())
    assert chosen['threshold'] == THRESHOLD and chosen['training_budget'] == 1000
    assert chosen['LR_C'] == 10 and chosen['no_further_tuning_on_confirmation']
    if (OUT / 'manifest.json').exists():
        print('Existing frozen fresh pool reused.', flush=True)
        return
    plan = {
        'created_at_utc': s.now(), 'status': 'frozen before fresh data/oracle outcomes',
        'pool': {'n': 10000, 'reference_positives': 100, 'prevalence': .01, 'split': 'official test', 'seed': POOL_SEED},
        'selected_candidate_sha256': hashlib.sha256(candidate.read_bytes()).hexdigest(),
        'candidate': chosen, 'model_seeds': SEEDS,
        'training': {'budget': 1000, 'initial': 100, 'batch_size': 10, 'random_exploration': .2,
                     'C': 10, 'class_weight': 'balanced', 'solver': 'lbfgs', 'max_iter': 1000},
        'methods': ['random', 'nearest_neighbor'],
        'execution_policies': ['direct_proxy_at_score_0.5', 'score_routing_at_0.03'],
        'primary_candidate': 'nearest_neighbor / score_routing_at_0.03',
        'comparators': ['full_scan', 'random/direct_proxy', 'random/score_routing_at_0.03', 'nearest_neighbor/direct_proxy'],
        'audit': 'Unchanged curation_study.audit_output,5/20/50/80/100% checkpoints; precision/recall LB targets .9/.9; alpha=.005 per two-sided interval.',
        'primary_summary': 'All5 models x20 audit draws; audit_seed=900000+model_seed*100+replicate (0..19). Fixed before outcomes; no best-seed selection.',
        'additional_diagnostic': 'Original audit_seed=model_seed,5 runs/policy, reported separately.',
        'selection_boundary': 'No threshold, C, training budget, sampler or prompt tuning on this pool; retain zero-positive/one-class/failure runs.',
        'label_visibility': 'Source classes only construct controlled prevalence and evaluate. Sampler receives only selected oracle labels; classifier sees selected labels; model API sees text+predicate only.',
        'confirmation_scope': 'Fresh query-level replication of a fixed query-specific training/execution policy; new LR is trained on paid samples within the new query. Not reuse of fitted old weights, not a new dataset family.',
        'cost': 'One real full scan; cache replay charges each policy its unique training+routing+audit+fallback rows. Actual new research spending is not the sum of replay costs. Local stage times reported; no monetary local rate assumed.',
        'api_working_budget_cny': 15, 'estimated_api_cost_cny': [1.5, 4.5],
        'runtime': 'Full-scan live latency measured; replay runtime is not policy live API latency.',
    }
    s.save(OUT / 'plan.json', plan)
    s.save(OUT / 'selected-candidate-snapshot.json', chosen)
    import pyarrow.parquet as pq
    source = ROOT / 'data/dbpedia-test.parquet'
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    assert source_hash == '05fed41640e97f93ffd442757f6a84170348cf0c7500ecbda9e95ddcd928c631'
    table = pq.read_table(source)
    names = json.loads(table.schema.metadata[b'huggingface'])['info']['features']['label']['names']
    assert table.num_rows == 70000 and names[12] == 'Film'
    raw = table.to_pydict()
    exclusions = [DEV / 'inputs.jsonl', s.OUT / 'inputs.jsonl', EVAL / 'inputs.jsonl']
    previous = [r for p in exclusions for r in s.jsonl(p)]
    seen_ids = {r['row_id'] for r in previous}
    seen_text = {canonical(r['text']) for r in previous}
    seen_title = {title_of(r['text']) for r in previous}
    rng = random.Random(POOL_SEED)
    rows = []; reference = []; counts = {}; skipped = 0
    negatives = [i for i in range(14) if i != 12]
    for label in range(14):
        wanted = 100 if label == 12 else 9900 // 13 + int(negatives.index(label) < 9900 % 13)
        indices = [i for i, value in enumerate(raw['label']) if value == label]
        rng.shuffle(indices); accepted = 0
        for i in indices:
            row_id = f'dbpedia14/test/{i}'
            text = f"Title: {raw['title'][i]}\nDescription: {raw['content'][i]}"
            norm, title = canonical(text), title_of(text)
            if row_id in seen_ids or norm in seen_text or title in seen_title:
                skipped += 1
                continue
            seen_ids.add(row_id); seen_text.add(norm); seen_title.add(title)
            rows.append({'row_id': row_id, 'text': text, 'content_hash': s.digest(text)})
            reference.append({'row_id': row_id, 'reference_label': int(label == 12),
                              'source_label': label, 'source_class': names[label]})
            accepted += 1
            if accepted == wanted:
                break
        assert accepted == wanted
        counts[names[label]] = accepted
    rng.shuffle(rows)
    assert len(rows) == 10000 and sum(r['reference_label'] for r in reference) == 100
    write_rows(OUT / 'inputs.jsonl', rows); write_rows(OUT / 'reference-labels.jsonl', reference)
    s.save(OUT / 'manifest.json', {
        'pool_id': OUT.name, 'created_at_utc': s.now(), 'dataset': s.DATASET, 'split': 'official test',
        'n': 10000, 'positives': 100, 'prevalence': .01, 'seed': POOL_SEED, 'class_counts': counts,
        'source_sha256': source_hash, 'inputs_sha256': s.digest(rows),
        'source_url': 'https://huggingface.co/datasets/fancyzhx/dbpedia_14/resolve/refs%2Fconvert%2Fparquet/dbpedia_14/test/0000.parquet',
        'exclusions': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in exclusions},
        'excluded_previous_rows': len(previous), 'skipped_candidates': skipped,
        'duplicate_rule': 'Row ID OR NFKC/case/whitespace-normalized full text OR title, against old10k+smoke100+used20k and within this pool.',
        'reference_labels_excluded_from_model_input': True,
    })
    s.save(OUT / 'oracle-config.json', {
        'request_config': s.CONFIG, 'system_prompt': s.SYSTEM, 'predicate_id': s.META['predicate_id'],
        'endpoint': s.API, 'backend_documented': 'DeepSeek-V4.1-Flash-1017',
        'checked_date': '2026-12-08', 'price_source': 'https://api-docs.deepseek.com/zh-cn/quick_start/pricing/',
        'thinking_source': 'https://api-docs.deepseek.com/guides/thinking_mode/',
        'model_list_source': 'https://api-docs.deepseek.com/api/list-models/',
        'currency': 'CNY', 'off_peak_per_million': {'cache_hit': .02, 'cache_miss': 1, 'output': 4},
        'peak_multiplier': 2, 'peak_rule': 'Asia/Shanghai weekdays09:00-12:00,14:00-18:00 except statutory holidays; Dec8 is a regular weekday.',
        'concurrency': 64, 'api_working_budget_cny': 15,
    })
    sources = [Path(__file__), ROOT / 'curation_study.py', ROOT / 'proxy_pilot.py', ROOT / 'pilot_scan.py']
    s.save(OUT / 'frozen-source-hashes.json', {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
    print('Prepared fresh10k /100 Film; excluded all prior30,100 rows plus normalized duplicates.', flush=True)


def embed():
    rows = s.jsonl(OUT / 'inputs.jsonl')
    if (OUT / 'embeddings.npy').exists():
        assert json.loads((OUT / 'embedding-config.json').read_text())['inputs_sha256'] == s.digest(rows)
        print('Reused frozen fresh-query embeddings.', flush=True)
        return
    vectors, meta = encode([r['text'] for r in rows])
    assert vectors.shape == (10000, 384) and np.isfinite(vectors).all()
    np.save(OUT / 'embeddings.npy', vectors)
    meta.update({'model': 'sentence-transformers/all-MiniLM-L6-v2', 'revision': REVISION,
                 'inputs_sha256': s.digest(rows), 'local_compute_cost_cny': None})
    s.save(OUT / 'embedding-config.json', meta)
    print(json.dumps(meta), flush=True)


def scan():
    config = json.loads((OUT / 'oracle-config.json').read_text())
    assert config['request_config'] == s.CONFIG and config['system_prompt'] == s.SYSTEM
    key = getpass.getpass('DeepSeek API key (hidden): ')
    metadata = s.fetch_json('https://api.deepseek.com/models', key=key)
    assert any(m['id'] == 'deepseek-flash' for m in metadata['data'])
    s.save(OUT / 'api-preflight.json', {'checked_at_utc': s.now(), 'models': metadata, 'credential_saved': False})
    # Reuse the tested concurrent scanner; the environment value exists only in this process.
    previous = os.environ.get('DEEPSEEK_API_KEY')
    os.environ['DEEPSEEK_API_KEY'] = key
    try:
        pilot.OUT = OUT; pilot.POOL_ID = OUT.name
        pilot.run(deadline=time.time() + 900, workers=64)
    finally:
        if previous is None:
            os.environ.pop('DEEPSEEK_API_KEY', None)
        else:
            os.environ['DEEPSEEK_API_KEY'] = previous
        key = None
    path = OUT / 'full-scan-summary.json'
    summary = json.loads(path.read_text())
    summary['interpretation'] = 'Real full oracle scan on a fresh fixed10k/1% query; compare prespecified LR policies via cached replay. No threshold tuning on this pool.'
    summary['pricing_note'] = 'Current China-region prices checked Dec8; token-based valuation by response timestamps, not invoice. Failed-request billing unknown.'
    summary['response_models'] = sorted({json.loads(p.read_text())['response']['model'] for p in (OUT / 'cache').glob('*.json')})
    s.save(path, summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['prepare', 'embed', 'scan'])
    command = parser.parse_args().command
    {'prepare': prepare, 'embed': embed, 'scan': scan}[command]()
