"""Prepare disjoint DBpedia plant pools locally; no model/API calls or results.

Reference classes construct controlled prevalence and remain evaluator-only.
These files are a data-stage deliverable, not a completed payoff experiment.
"""
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path[:0] = ['/private/tmp/de-pilot-libs', '/private/tmp/de-pilot-ml']
import pyarrow.parquet as pq

import deepseek_smoke as s
from curation_prepare import canonical, title_of, write_rows, REVISION

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'artifacts/dbpedia-plant-preparation-v1'
PLANT = 10
SEED = 2026120901
PRIOR = [ROOT / 'artifacts' / name for name in [
    'deepseek-smoke-2026-12-07/inputs.jsonl',
    'dbpedia-film-10k-p001-v1/inputs.jsonl',
    'dbpedia-film-10k-p001-v1/curation-study-2026-12-08/evaluation/inputs.jsonl',
    'dbpedia-film-fresh-10k-p001-v1/inputs.jsonl',
    'dbpedia-scale-10k-50k-p001-v1/50k/inputs.jsonl',
    'dbpedia-rarity-10k-50k-p0001-v1/new-inputs.jsonl',
    'rare-positive-grid-ab-v1/new-inputs.jsonl',
]]
SOURCE_HASHES = {
    'train': '0640e4664a99cc94c47db1d7b2e01c14455d5bbecb8183ad1f93bde59f3f28ee',
    'test': '05fed41640e97f93ffd442757f6a84170348cf0c7500ecbda9e95ddcd928c631',
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def negatives(n):
    labels = [i for i in range(14) if i != PLANT]
    return {label: n // 13 + int(j < n % 13) for j, label in enumerate(labels)}


def prepare():
    if (OUT / 'prepared.json').exists():
        manifest = json.loads((OUT / 'prepared.json').read_text())
        for name, expected in manifest['files'].items():
            assert sha(OUT / name) == expected, name
        print('Existing prepared files verified; no resampling or model calls.')
        return
    if OUT.exists():
        raise RuntimeError('Partial output exists; inspect before replacing it.')
    prior = [row for path in PRIOR for row in s.jsonl(path)]
    seen_ids = {r['row_id'] for r in prior}
    seen_text = {canonical(r['text']) for r in prior}
    seen_title = {title_of(r['text']) for r in prior}
    assert len(seen_ids) == 90575
    OUT.mkdir(parents=True)
    s.save(OUT / 'plan.json', {
        'created_at_utc': s.now(), 'status': 'data preparation only; no outcome inspection',
        'dataset': s.DATASET, 'predicate_id': 'dbpedia_is_plant_v1',
        'reference_mapping': 'source class Plant (zero-based 10) versus other classes',
        'selection_seed': SEED, 'query_split': 'train', 'evaluation_split': 'test',
        'query_settings': [{'n': n, 'prevalence': p} for n in [10000, 50000] for p in [.01, .001]],
        'standalone_evaluation': {'n': 20000, 'prevalence': .01, 'positives': 200},
        'initial_transfer_settings': {
            'methods': ['random', 'nearest_neighbor'], 'model_seeds': [11, 23, 37, 53, 71],
            'training_budget': 1000, 'initial': 100, 'batch_size': 10,
            'nn_random_exploration': .2, 'lr_C': 10, 'class_weight': 'balanced',
            'solver': 'lbfgs', 'max_iter': 1000, 'lr_decision_threshold': .5,
            'routing_threshold': .03, 'encoder_revision': REVISION,
            'audit': 'Existing frozen audit protocol; not run in this preparation.',
        },
        'scope': 'First transfer check with the unchanged film-selected configuration; '
                 'additional budget/method comparisons are subsequent development, not run here.',
        'independence': '10k is nested in 50k; prevalence pools share negatives and some positives. '
                        'These four settings are dependent. Evaluation is disjoint from query pools '
                        'and all previous film records by ID, normalized full text and title.',
        'source_hashes': SOURCE_HASHES,
        'prior_inputs': {str(p.relative_to(ROOT)): sha(p) for p in PRIOR},
        'prior_unique_rows_excluded': 90575,
        'label_visibility': 'Class labels used only for pool construction/evaluation; inputs.jsonl '
                            'contains row_id, text and content_hash only.',
        'oracle_status': 'Not called. Plant requires its own predicate/prompt and request hashes; '
                         'film oracle responses must never be reused as plant answers.',
        'handoff_status': 'The supplied teammate Markdown attachment path was unavailable. '
                          'No claims about its contents or Jev results have been made.',
        'uncompleted': ['embeddings', 'plant prompt and oracle preflight', 'full DeepSeek scan',
                        'proxy training', 'routing and audit replay', 'Jev alignment', 'payoff results'],
    })
    rng = random.Random(SEED)
    rowmap, references, selections = {}, {}, {}
    skipped = Counter()

    def load(split):
        source = ROOT / f'data/dbpedia-{split}.parquet'
        assert sha(source) == SOURCE_HASHES[split]
        table = pq.read_table(source)
        names = json.loads(table.schema.metadata[b'huggingface'])['info']['features']['label']['names']
        assert names[PLANT] == 'Plant'
        raw = table.to_pydict()
        indices = {label: [] for label in range(14)}
        for i, label in enumerate(raw['label']):
            indices[label].append(i)
        for items in indices.values():
            rng.shuffle(items)
        return raw, names, indices

    def take(split, raw, names, indices, label, wanted):
        accepted = []
        if wanted == 0:
            return accepted
        for i in indices[label]:
            row_id = f'dbpedia14/{split}/{i}'
            text = f"Title: {raw['title'][i]}\nDescription: {raw['content'][i]}"
            norm, title = canonical(text), title_of(text)
            if row_id in seen_ids or norm in seen_text or title in seen_title:
                skipped[split] += 1
                continue
            seen_ids.add(row_id); seen_text.add(norm); seen_title.add(title)
            rowmap[row_id] = {'row_id': row_id, 'text': text, 'content_hash': s.digest(text)}
            references[row_id] = {'row_id': row_id, 'reference_label': int(label == PLANT),
                                 'source_label': label, 'source_class': names[label]}
            accepted.append(row_id)
            if len(accepted) == wanted:
                break
        assert len(accepted) == wanted, (split, label, wanted, len(accepted))
        return accepted

    raw, names, indices = load('train')
    small_counts, large_counts = negatives(9900), negatives(49500)
    small, large, base_by_class = [], [], {}
    for label in range(14):
        count = 500 if label == PLANT else large_counts[label]
        accepted = take('train', raw, names, indices, label, count)
        base_by_class[label] = accepted
        large.extend(accepted)
        small.extend(accepted[:100 if label == PLANT else small_counts[label]])
    rng.shuffle(large); rng.shuffle(small)
    selections['p1pct/50k'], selections['p1pct/10k'] = large, small

    extra_small, extra_large = [], []
    rare_small_counts, rare_large_counts = negatives(9990), negatives(49950)
    for label in large_counts:
        accepted = take('train', raw, names, indices, label,
                        rare_large_counts[label] - large_counts[label])
        extra_large.extend(accepted)
        extra_small.extend(accepted[:rare_small_counts[label] - small_counts[label]])
    rng.shuffle(extra_small); rng.shuffle(extra_large)
    kept_small = set(base_by_class[PLANT][:10])
    kept_large = kept_small | set(base_by_class[PLANT][100:140])
    for size, base, kept, extra in [('10k', small, kept_small, extra_small),
                                    ('50k', large, kept_large, extra_large)]:
        replacement = iter(extra)
        selections[f'p0p1pct/{size}'] = [
            next(replacement) if references[r]['reference_label'] and r not in kept else r
            for r in base]
        assert next(replacement, None) is None
    assert len(rowmap) == 50450

    raw, names, indices = load('test')
    evaluation = []
    for label in range(14):
        evaluation.extend(take('test', raw, names, indices, label,
                               200 if label == PLANT else negatives(19800)[label]))
    rng.shuffle(evaluation)
    selections['evaluation-20k-p1pct'] = evaluation

    settings = []
    for name, ids in selections.items():
        directory = OUT / name
        directory.mkdir(parents=True)
        rows = [rowmap[i] for i in ids]
        labels = [references[i] for i in ids]
        pos = sum(r['reference_label'] for r in labels)
        is_eval = name.startswith('evaluation')
        write_rows(directory / 'inputs.jsonl', rows)
        write_rows(directory / 'reference-labels.jsonl', labels)
        s.save(directory / 'manifest.json', {
            'dataset': s.DATASET, 'predicate_id': 'dbpedia_is_plant_v1',
            'split': 'test' if is_eval else 'train', 'n': len(ids), 'positives': pos,
            'prevalence': pos / len(ids), 'inputs_sha256': s.digest(rows),
            'reference_sha256': s.digest(labels), 'source_sha256': SOURCE_HASHES['test' if is_eval else 'train'],
            'class_counts': dict(Counter(r['source_class'] for r in labels)),
            'role': 'standalone LR evaluation only' if is_eval else 'query pool',
            'independent_confirmation_result': False,
        })
        settings.append({'path': name, 'n': len(ids), 'positives': pos, 'evaluation_only': is_eval})
    for p in ['p1pct', 'p0p1pct']:
        assert set(selections[f'{p}/10k']) < set(selections[f'{p}/50k'])
    s.save(OUT / 'settings.json', settings)
    s.save(OUT / 'prepared.json', {
        'created_at_utc': s.now(), 'status': 'data ready; no experiment results',
        'unique_query_rows': 50450, 'evaluation_rows': 20000,
        'prior_unique_rows_excluded': 90575, 'skipped_candidates': dict(skipped),
        'api_calls': 0, 'api_spending_cny': 0,
        'files': {str(p.relative_to(OUT)): sha(p) for p in sorted(OUT.rglob('*')) if p.is_file()},
    })
    print(json.dumps(settings, ensure_ascii=False))


if __name__ == '__main__':
    prepare()
