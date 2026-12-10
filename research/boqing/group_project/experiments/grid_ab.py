"""Predeclared rare-positive grid plus fixed Query-guided discovery comparison."""
import argparse
from collections import Counter
import hashlib
import json
import random
import time

import numpy as np

import deepseek_smoke as s
import fresh_query_evaluate as evaluator
from curation_prepare import canonical, title_of, write_rows, encode, REVISION, QUERIES, DEST as CURATION
from curation_study import trajectory as original_trajectory
from evaluate_scale_query import load_pool
from fresh_query_scan import ROOT
from proxy_pilot import metrics
from rarity_query import DEST as RARE
from scale_query import DEST as PARENT
from threadpoolctl import threadpool_limits

DEST = ROOT / 'artifacts/rare-positive-grid-ab-v1'
SEED = 2026120807
LEVELS = [('p1pct', .01), ('p0p5pct', .005), ('p0p2pct', .002), ('p0p1pct', .001), ('p0p05pct', .0005)]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare():
    if (DEST / 'prepared.json').exists():
        print('Fixed grid pools reused; no resampling.', flush=True); return
    DEST.mkdir(parents=True, exist_ok=True)
    bases = {('one', size): s.jsonl(PARENT / size / 'inputs.jsonl') for size in ['10k', '50k']}
    bases.update({('rare', size): s.jsonl(RARE / size / 'inputs.jsonl') for size in ['10k', '50k']})
    refs = {r['row_id']: r for path in [PARENT / '50k/reference-labels.jsonl', RARE / 'new-reference-labels.jsonl'] for r in s.jsonl(path)}
    rowmap = {r['row_id']: r for rows in bases.values() for r in rows}
    rng = random.Random(SEED)
    positive = lambda rows: {r['row_id'] for r in rows if refs[r['row_id']]['reference_label']}
    original = {size: positive(bases['one', size]) for size in ['10k', '50k']}
    rare = {size: positive(bases['rare', size]) for size in ['10k', '50k']}
    keep = {}; prev_small, prev_large = rare['10k'], rare['50k']
    for name, small_n, large_n in [('p0p2pct', 20, 100), ('p0p5pct', 50, 250)]:
        small = prev_small | set(rng.sample(sorted(original['10k'] - prev_small), small_n - len(prev_small)))
        large = prev_large | small
        large |= set(rng.sample(sorted(original['50k'] - original['10k'] - large), large_n - len(large)))
        keep[name, '10k'], keep[name, '50k'] = small, large
        prev_small, prev_large = small, large
    keep['p0p05pct', '10k'] = set(rng.sample(sorted(rare['10k']), 5))
    keep['p0p05pct', '50k'] = keep['p0p05pct', '10k'] | set(rng.sample(sorted(rare['50k'] - original['10k']), 20))
    plan = json.loads((RARE / 'plan.json').read_text())
    plan.update({'created_at_utc': s.now(), 'status': 'fixed before new grid/Query-guided outcomes; prior1%/0.1% results known',
                 'levels': [{'name': name, 'prevalence': p} for name, p in LEVELS], 'selection_seed': SEED,
                 'methods': ['random', 'nearest_neighbor'], 'all_comparison_methods': ['random', 'nearest_neighbor', 'query_guided'],
                 'primary_summary': 'Same5 training seeds x20 audit draws/policy; original-five separately retained.',
                 'new_policy_runs': 4620, 'new_training_trajectories': 110, 'existing_policy_runs_reused': 1680,
                 'query_guided': {'queries': QUERIES, 'per_batch': '4 film-query +4 hard-negative-query +2 random', 'diversity_penalty': .15,
                                  'query_embeddings_path': str((CURATION / 'query-embeddings.npy').relative_to(ROOT)),
                                  'query_embedding_sha256': sha(CURATION / 'query-embeddings.npy'), 'retuned': False},
                 'pool_design': 'Fixed nested positive/negative subsets, same source/negative-class mixture; original negative records retained. Mostly shared rows across prevalence;10k nested in50k.',
                 'interpretation': 'Dependent development sensitivity and same-gate A/B, not independent confirmation or per-method optimized-threshold comparison.',
                 'new_negative_exclusion_rows': 90550, 'expected_new_unique_labels': 25, 'expected_new_off_peak_api_cost_cny': .005,
                 'api_working_budget_cny': 1., 'embedding_accounting': 'Reuse exact stored row vectors; encode only new25 with same pinned encoder. Assembly/warm timings measured; no new full-pool cold-embedding timing or hardware invoice.',
                 'no_new_human_curation': True, 'future_AB_not_run': ['training budget', 'oracle choice', 'per-method threshold optimization']})
    s.save(DEST / 'plan.json', plan)
    oracle = json.loads((RARE / 'oracle-config.json').read_text())
    oracle.update({'cache_scope': 'Reuse prior50,450 exact-request responses;25 supplemental negatives only.', 'new_unique_labels': 25})
    s.save(DEST / 'oracle-config.json', oracle)
    base_manifest = json.loads((RARE / '50k/manifest.json').read_text())
    prior_paths = [ROOT / p for p in base_manifest['new_negative_exclusions']] + [RARE / 'new-inputs.jsonl']
    prior = [r for path in prior_paths for r in s.jsonl(path)]; assert len(prior) == 90550
    seen_ids = {r['row_id'] for r in prior}; seen_text = {canonical(r['text']) for r in prior}; seen_title = {title_of(r['text']) for r in prior}
    import pyarrow.parquet as pq
    source = ROOT / 'data/dbpedia-train.parquet'; assert sha(source) == base_manifest['source_sha256']
    table = pq.read_table(source); raw = table.to_pydict()
    names = json.loads(table.schema.metadata[b'huggingface'])['info']['features']['label']['names']
    negatives = [i for i in range(14) if i != 12]
    counts = {key: Counter(refs[r['row_id']]['source_label'] for r in rows) for key, rows in bases.items()}
    new_rows = []; new_refs = []; low_small = []
    additions = {('p0p5pct', size): set() for size in ['10k', '50k']}
    additions.update({('p0p2pct', size): set() for size in ['10k', '50k']})
    old_new_ids = {r['row_id'] for r in s.jsonl(RARE / 'new-inputs.jsonl')}
    rare_small_ids = {r['row_id'] for r in bases['rare', '10k']}
    for label in negatives:
        j = negatives.index(label)
        target = lambda n: n // 13 + int(j < n % 13)
        small_candidates = sorted(i for i in old_new_ids & rare_small_ids if refs[i]['source_label'] == label)
        large_candidates = {i for i in old_new_ids if refs[i]['source_label'] == label}
        prev_s, prev_l = set(), set()
        for name, neg_small, neg_large in [('p0p5pct', 9950, 49750), ('p0p2pct', 9980, 49900)]:
            need_s = target(neg_small) - counts['one', '10k'][label]
            need_l = target(neg_large) - counts['one', '50k'][label]
            selected_s = prev_s | set(rng.sample(sorted(set(small_candidates) - prev_s), need_s - len(prev_s)))
            selected_l = prev_l | selected_s
            selected_l |= set(rng.sample(sorted(large_candidates - selected_l), need_l - len(selected_l)))
            additions[name, '10k'].update(selected_s); additions[name, '50k'].update(selected_l)
            prev_s, prev_l = selected_s, selected_l
        wanted = target(49975) - counts['rare', '50k'][label]
        small_wanted = target(9995) - counts['rare', '10k'][label]
        indices = [i for i, value in enumerate(raw['label']) if value == label]; rng.shuffle(indices)
        accepted = []
        for i in indices:
            row_id = f'dbpedia14/train/{i}'
            text = f"Title: {raw['title'][i]}\nDescription: {raw['content'][i]}"
            norm, title = canonical(text), title_of(text)
            if row_id in seen_ids or norm in seen_text or title in seen_title:
                continue
            seen_ids.add(row_id); seen_text.add(norm); seen_title.add(title)
            row = {'row_id': row_id, 'text': text, 'content_hash': s.digest(text)}
            accepted.append(row); new_refs.append({'row_id': row_id, 'reference_label': 0, 'source_label': label, 'source_class': names[label]})
            if len(accepted) == wanted: break
        assert len(accepted) == wanted >= small_wanted
        new_rows.extend(accepted); low_small.extend(rng.sample(accepted, small_wanted))
    assert len(new_rows) == 25 and len(low_small) == 5
    rowmap.update({r['row_id']: r for r in new_rows}); refs.update({r['row_id']: r for r in new_refs})
    additions['p0p05pct', '10k'] = {r['row_id'] for r in low_small}
    additions['p0p05pct', '50k'] = {r['row_id'] for r in new_rows}
    write_rows(DEST / 'new-inputs.jsonl', new_rows); write_rows(DEST / 'new-reference-labels.jsonl', new_refs)
    settings = []; new_pools = {}
    for name, prevalence in LEVELS:
        for size, n in [('10k', 10000), ('50k', 50000)]:
            existing = name in ('p1pct', 'p0p1pct')
            directory = (PARENT if name == 'p1pct' else RARE) / size if existing else DEST / 'pools' / name / size
            if not existing:
                directory.mkdir(parents=True, exist_ok=True)
                base_kind = 'rare' if name == 'p0p05pct' else 'one'
                base_dir = (RARE if base_kind == 'rare' else PARENT) / size
                extra = [rowmap[i] for i in sorted(additions[name, size])]; rng.shuffle(extra); it = iter(extra)
                rows = [next(it) if refs[r['row_id']]['reference_label'] and r['row_id'] not in keep[name, size] else r for r in bases[base_kind, size]]
                gold = [refs[r['row_id']] for r in rows]; assert len(rows) == n and sum(r['reference_label'] for r in gold) == len(keep[name, size])
                write_rows(directory / 'inputs.jsonl', rows); write_rows(directory / 'reference-labels.jsonl', gold)
                s.save(directory / 'manifest.json', {'n': n, 'positives': len(keep[name, size]), 'prevalence': prevalence,
                       'inputs_sha256': s.digest(rows), 'base_pool': str(base_dir.relative_to(ROOT)), 'replacement_count': len(extra),
                       'class_counts': dict(Counter(r['source_class'] for r in gold)), 'split': 'train', 'independent_confirmation': False,
                       'new25_exclusions': {str(path.relative_to(ROOT)): sha(path) for path in prior_paths}})
                s.save(directory / 'plan.json', {**plan, 'pool_n': n, 'reference_prevalence': prevalence})
                new_pools[name, size] = {r['row_id'] for r in rows}
            key = f'{name}-{size}'; qdir = DEST / 'query-guided' / key; qdir.mkdir(parents=True, exist_ok=True)
            s.save(qdir / 'plan.json', {**plan, 'methods': ['query_guided'], 'pool_n': n, 'reference_prevalence': prevalence,
                                      'data_directory': str(directory.relative_to(ROOT))})
            settings.append({'key': key, 'prevalence': prevalence, 'n': n, 'size': size, 'data_directory': str(directory.relative_to(ROOT)),
                             'main_results_directory': str(directory.relative_to(ROOT)), 'query_guided_directory': str(qdir.relative_to(ROOT)), 'new_main': not existing})
    for name in ['p0p5pct', 'p0p2pct', 'p0p05pct']:
        assert new_pools[name, '10k'] < new_pools[name, '50k']
    index = []
    for rows, cached_dir, new in [(bases['one', '50k'], PARENT / '50k/cache', False),
                                  (s.jsonl(RARE / 'new-inputs.jsonl'), RARE / 'cache', False), (new_rows, DEST / 'cache', True)]:
        for r in rows:
            path = cached_dir / (s.digest(s.request_for(r)) + '.json')
            index.append({'row_id': r['row_id'], 'cache_path': str(path.relative_to(ROOT)), 'new_label': new,
                          'frozen_existing_response_sha256': None if new else sha(path)})
    assert len(index) == 50475 and len({r['row_id'] for r in index}) == 50475
    write_rows(DEST / 'cache-index.jsonl', index); s.save(DEST / 'settings.json', settings)
    s.save(DEST / 'prepared.json', {'created_at_utc': s.now(), 'new_settings': 6, 'query_guided_settings': 10,
                                  'new_unique_labels': 25, 'previous_unique_rows_excluded': 90550})
    print('Prepared6 new prevalence settings and10 Query-guided comparisons;25 new labels needed.', flush=True)


def embed():
    new = s.jsonl(DEST / 'new-inputs.jsonl')
    if not (DEST / 'new-embeddings.npy').exists():
        X, meta = encode([r['text'] for r in new]); np.save(DEST / 'new-embeddings.npy', X)
        s.save(DEST / 'new-embedding-config.json', {**meta, 'inputs_sha256': s.digest(new), 'n': 25})
    vector_map = {r['row_id']: x for r, x in zip(new, np.load(DEST / 'new-embeddings.npy'))}
    for setting in json.loads((DEST / 'settings.json').read_text()):
        if not setting['new_main']: continue
        directory = ROOT / setting['data_directory']
        if (directory / 'embeddings.npy').exists(): continue
        rows = s.jsonl(directory / 'inputs.jsonl'); base_dir = ROOT / json.loads((directory / 'manifest.json').read_text())['base_pool']
        started = time.perf_counter()
        base_rows = s.jsonl(base_dir / 'inputs.jsonl'); base_X = np.load(base_dir / 'embeddings.npy')
        same_size_rare = RARE / setting['size']; rare_rows = s.jsonl(same_size_rare / 'inputs.jsonl'); rare_X = np.load(same_size_rare / 'embeddings.npy')
        vectors = {r['row_id']: x for r, x in zip(rare_rows, rare_X)}
        vectors.update({r['row_id']: x for r, x in zip(base_rows, base_X)}); vectors.update(vector_map)
        X = np.stack([vectors[r['row_id']] for r in rows]); assert X.shape == (setting['n'], 384)
        np.save(directory / 'embeddings.npy', X)
        s.save(directory / 'embedding-config.json', {'model': 'sentence-transformers/all-MiniLM-L6-v2', 'revision': REVISION,
               'inputs_sha256': s.digest(rows), 'n': len(rows), 'device': 'reuse_stored_row_vectors', 'assembly_seconds': time.perf_counter() - started,
               'base_pool': str(base_dir.relative_to(ROOT)), 'additional_source': str(same_size_rare.relative_to(ROOT)),
               'full_pool_cold_embedding_time_measured_this_revision': False, 'local_compute_cost_cny': None})
    print('Pinned embeddings assembled for6 new settings; only25 new texts encoded.', flush=True)


def freeze():
    paths = [ROOT / name for name in ['grid_ab.py', 'grid_ab_scan.py', 'fresh_query_evaluate.py', 'curation_study.py',
                                    'proxy_pilot.py', 'deepseek_smoke.py', 'curation_prepare.py', 'evaluate_scale_query.py', 'scale_query.py']]
    paths += [ROOT.parent / 'rare-positive-ab-plan.md', CURATION / 'query-embeddings.npy', CURATION / 'plan.json']
    for parent in [PARENT, RARE]:
        for size in ['10k', '50k']:
            paths += [parent / size / name for name in ['inputs.jsonl', 'reference-labels.jsonl', 'embeddings.npy',
                      'embedding-config.json', 'manifest.json', 'policy-runs.csv', 'policy-summary.json',
                      'model-scores-and-training.npz', 'policy-masks.npz']]
    paths += [p for p in DEST.rglob('*') if p.is_file() and p.name != 'frozen-before-evaluation.json']
    hashes = {str(path.relative_to(ROOT.parent)): sha(path) for path in paths}
    path = DEST / 'frozen-before-evaluation.json'
    assert not path.exists(), 'Do not re-freeze after evaluation.'
    s.save(path, {'created_at_utc': s.now(), 'prior_1pct_and_0p1pct_results_known': True, 'new_results_not_evaluated_yet': True, 'files': hashes})
    print('Frozen grid protocol, data, vectors, source and query descriptions.', flush=True)


def check_frozen():
    for name, digest in json.loads((DEST / 'frozen-before-evaluation.json').read_text())['files'].items():
        assert sha(ROOT.parent / name) == digest, name


def read_cache():
    cache = {}
    for item in s.jsonl(DEST / 'cache-index.jsonl'):
        path = ROOT / item['cache_path']; data = path.read_bytes()
        if not item['new_label']: assert hashlib.sha256(data).hexdigest() == item['frozen_existing_response_sha256']
        record = json.loads(data); assert record['row_id'] == item['row_id']
        assert s.inspect_response(record['response'])['prediction'] == record['prediction']
        cache[record['row_id']] = record
    assert len(cache) == len({r['response']['id'] for r in cache.values()}) == 50475
    return cache


def full_summary(data_dir, result_dir, cache):
    rows, _, oracle, gold, costs = load_pool(data_dir, cache); m = metrics(oracle, gold)
    summary = {'n': len(rows), 'complete': True, 'reference_positives': int(gold.sum()), 'oracle_positives': int(oracle.sum()),
               'total_known_cached_cost_cny': float(costs.sum()), 'confusion_matrix': {k: m[k] for k in ['tp', 'fp', 'tn', 'fn']},
               **{k: m[k] for k in ['precision', 'recall', 'f1', 'fpr']},
               'reference_quality_feasible': m['precision'] >= .9 and m['recall'] >= .9,
               'full_pool_live_scan_this_revision': False, 'data_directory': str(data_dir.relative_to(ROOT))}
    s.save(result_dir / 'full-scan-summary.json', summary)


def evaluate():
    check_frozen(); cache = read_cache()
    Q = np.load(CURATION / 'query-embeddings.npy'); assert Q.shape == (8, 384)
    assert json.loads((CURATION / 'plan.json').read_text())['query_texts'] == QUERIES
    previous_out, previous_load, previous_trajectory = evaluator.OUT, evaluator.load, evaluator.trajectory
    try:
        for setting in json.loads((DEST / 'settings.json').read_text()):
            data_dir = ROOT / setting['data_directory']; data = load_pool(data_dir, cache)
            outputs = ([ROOT / setting['main_results_directory']] if setting['new_main'] else []) + [ROOT / setting['query_guided_directory']]
            for result_dir in outputs:
                if (result_dir / 'evaluation-meta.json').exists():
                    print('Reuse completed', result_dir.name, flush=True); continue
                full_summary(data_dir, result_dir, cache)
                evaluator.OUT = result_dir; evaluator.load = lambda data=data: data
                evaluator.trajectory = previous_trajectory
                if result_dir == ROOT / setting['query_guided_directory']:
                    started = time.perf_counter()
                    with threadpool_limits(limits=1):
                        similarities = data[1] @ Q.T
                    query_scores = np.c_[similarities[:, :4].max(axis=1), similarities[:, 4:].max(axis=1)]
                    s.save(result_dir / 'query-preprocessing.json', {'query_scoring_seconds': time.perf_counter() - started,
                           'query_embeddings_reused': True, 'query_embedding_source': str(CURATION.relative_to(ROOT)),
                           'query_design_work_unpriced': True, 'charged_once_per_query_not_per_audit_draw': True})
                    def trajectory(X, query, seed, method, clusters, unused_scores, curated, budget=1000):
                        assert method == 'query_guided'
                        return original_trajectory(X, query, seed, method, clusters, query_scores, curated, budget)
                    evaluator.trajectory = trajectory
                evaluator.main()
                print('Completed grid/AB', setting['key'], result_dir.name, flush=True)
    finally:
        evaluator.OUT, evaluator.load, evaluator.trajectory = previous_out, previous_load, previous_trajectory
    print('Completed4620 new policy replays;1680 existing results reused;labeling API calls=0.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['prepare', 'embed', 'freeze', 'evaluate'])
    globals()[parser.parse_args().command]()
