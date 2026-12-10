"""Prepare a label-blind curator packet and an untouched reference evaluation pool."""
import sys
sys.path.insert(0, '/private/tmp/de-pilot-ml')
sys.path.insert(0, '/private/tmp/de-pilot-libs')
import hashlib
import json
from pathlib import Path
import random
import time
import unicodedata

import numpy as np
import deepseek_smoke as s
from pilot_scan import OUT, ROOT

DEST = OUT / 'curation-study-2026-12-08'
EVAL = DEST / 'evaluation'
REVISION = '1110a243fdf4706b3f48f1d95db1a4f5529b4d41'
QUERIES = [
    'A film or movie. The description is about the film itself, its director, cast and plot.',
    'A documentary film about real people or historical events.',
    'An animated short film, silent movie, or television film.',
    'An international feature film, drama, comedy or thriller directed and released in a given year.',
    'A novel or book that was adapted into a movie. The entity is the book, not the film.',
    'A soundtrack album or musical score released for a film. The entity is an album.',
    'A film production or distribution company, animation studio or cinema business.',
    'A person who is a film actor, actress, film director, producer or screenwriter.',
]


def canonical(text):
    return ' '.join(unicodedata.normalize('NFKC', text).casefold().split())


def title_of(text):
    return canonical(text.split('\n', 1)[0].removeprefix('Title: '))


def write_rows(path, rows):
    path.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows))


def encode(texts):
    import torch
    from transformers import AutoModel, AutoTokenizer
    started = time.perf_counter()
    name = 'sentence-transformers/all-MiniLM-L6-v2'
    tokenizer = AutoTokenizer.from_pretrained(name, revision=REVISION, local_files_only=True)
    model = AutoModel.from_pretrained(name, revision=REVISION, local_files_only=True,
                                    use_safetensors=True).eval()
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    torch.set_num_threads(6)
    model.to(device)
    vectors = []
    compute_start = time.perf_counter()
    for start in range(0, len(texts), 128):
        batch = tokenizer(texts[start:start+128], padding=True, truncation=True,
                          max_length=256, return_tensors='pt').to(device)
        with torch.inference_mode():
            output = model(**batch).last_hidden_state
            mask = batch['attention_mask'].unsqueeze(-1)
            vector = (output * mask).sum(1) / mask.sum(1).clamp(min=1)
            vector = torch.nn.functional.normalize(vector, p=2, dim=1)
        vectors.append(vector.cpu().numpy())
        if start % 5120 == 0:
            print('Encoded', min(start+128, len(texts)), '/', len(texts), flush=True)
    return np.concatenate(vectors), {'device': device, 'revision': REVISION,
            'compute_seconds': time.perf_counter()-compute_start,
            'load_and_compute_seconds': time.perf_counter()-started,
            'pooling': 'masked mean, L2 normalized', 'max_length': 256}


def prepare():
    DEST.mkdir(exist_ok=True)
    EVAL.mkdir(exist_ok=True)
    plan = {
        'created_at_utc': s.now(), 'status': 'frozen before curator choices and evaluation',
        'training_pool': str(OUT), 'budgets': [100, 200, 500, 1000],
        'seeds': [11, 23, 37, 53, 71],
        'proxy': {'model': 'class-weighted LogisticRegression', 'C': 10,
                  'threshold': .5, 'max_iter': 1000, 'solver': 'lbfgs'},
        'methods': ['random', 'nearest_neighbor', 'cluster_bandit', 'query_guided',
                    'ai_curated_then_random', 'ai_curated_then_nn'],
        'algorithm_initial': 'Shared uniform initial100; batches of10; 20% global exploration.',
        'cluster_bandit': '50 MiniBatchKMeans clusters, Beta(1,1) Thompson sampling by observed positive yield.',
        'query_guided': '4 film-query neighbors + 4 hard-negative-query neighbors + 2 random per batch; diversity penalty=.15.',
        'query_texts': QUERIES,
        'curator': 'One AI curator selects100 texts from180 retrieved candidates without oracle/reference labels. '
                   'Target approximately40 diverse films,40 movie-adjacent negatives,20 ordinary negatives; '
                   'text judgment may change exact composition. Retain all choices, including mistakes.',
        'curator_extension': 'Fixed100 curated warm start; random or NN extension to common budgets. '
                             'Five seeds do not represent five independent curators.',
        'training_labels': 'Cached DeepSeek for every main comparison; separate AI-label ablation at100.',
        'evaluation': 'One new20k/1% official-test pool,200 Film, fixed negative-class mixture; '
                      'exclude normalized full-text or title duplicates with the development/smoke pools. '
                      'Reference labels used only by evaluator, no LLM calls on test rows.',
        'no_test_tuning': True,
        'payoff': 'Original development query pool and unchanged audit; unique charged oracle rows, '
                  'historical CNY token cost, local timing. Test metrics do not certify test-query payoff.',
        'accounting': 'AI curation work and preprocessing are not free; report inspected texts/tokens, '
                      'unpriced curation overhead and residual API margin. No fictitious human hourly rate.',
        'new_paid_api_calls': 0,
    }
    if not (DEST/'plan.json').exists():
        s.save(DEST/'plan.json', plan)
    train = s.jsonl(OUT/'inputs.jsonl')
    smoke = s.jsonl(s.OUT/'inputs.jsonl')
    if not (EVAL/'manifest.json').exists():
        import pyarrow.parquet as pq
        source = ROOT/'data/dbpedia-test.parquet'
        table = pq.read_table(source)
        names = json.loads(table.schema.metadata[b'huggingface'])['info']['features']['label']['names']
        assert names[12] == 'Film' and table.num_rows == 70000
        raw = table.to_pydict()
        seen_text = {canonical(r['text']) for r in train+smoke}
        seen_title = {title_of(r['text']) for r in train+smoke}
        rng = random.Random(2026120801)
        rows, labels, excluded = [], [], 0
        negatives = [i for i in range(14) if i != 12]
        for label in range(14):
            wanted = 200 if label == 12 else 19800//13 + int(negatives.index(label) < 19800%13)
            indices = [i for i, value in enumerate(raw['label']) if value == label]
            rng.shuffle(indices)
            accepted = 0
            for i in indices:
                text = f"Title: {raw['title'][i]}\nDescription: {raw['content'][i]}"
                key, title = canonical(text), title_of(text)
                if key in seen_text or title in seen_title:
                    excluded += 1
                    continue
                seen_text.add(key); seen_title.add(title)
                row_id = f'dbpedia14/test/{i}'
                rows.append({'row_id': row_id, 'text': text, 'content_hash': s.digest(text)})
                labels.append({'row_id': row_id, 'reference_label': int(label == 12),
                               'source_class': names[label]})
                accepted += 1
                if accepted == wanted:
                    break
            assert accepted == wanted
        rng.shuffle(rows)
        assert len(rows) == 20000 and sum(r['reference_label'] for r in labels) == 200
        write_rows(EVAL/'inputs.jsonl', rows)
        write_rows(EVAL/'reference-labels.jsonl', labels)
        s.save(EVAL/'manifest.json', {'n': 20000, 'positives': 200, 'prevalence': .01,
               'split': 'official test', 'seed': 2026120801,
               'source_url': 'https://huggingface.co/datasets/fancyzhx/dbpedia_14/resolve/refs%2Fconvert%2Fparquet/dbpedia_14/test/0000.parquet',
               'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
               'inputs_sha256': s.digest(rows), 'excluded_duplicate_candidates': excluded,
               'exclusion': 'NFKC/case/whitespace-normalized full text OR title, against dev/smoke/within eval',
               'created_at_utc': s.now(), 'use': 'reference-only LR generalization diagnostic; no oracle/audit on test'})
    if not (DEST/'query-embeddings.npy').exists():
        query_vectors, meta = encode(QUERIES)
        np.save(DEST/'query-embeddings.npy', query_vectors)
        s.save(DEST/'query-embedding-config.json', meta)
    if not (DEST/'curator-packet.jsonl').exists():
        X = np.load(OUT/'embeddings.npy')
        Q = np.load(DEST/'query-embeddings.npy')
        scores = X @ Q.T
        rng = np.random.default_rng(2026120802)
        chosen = []
        # Balanced query retrieval exposes only text to the curator, not labels or source class.
        for start, stop, wanted in [(0, 4, 60), (4, 8, 80)]:
            ranks = [np.argsort(-scores[:,j], kind='stable').tolist() for j in range(start, stop)]
            count = 0
            while count < wanted:
                for rank in ranks:
                    while rank[0] in chosen:
                        rank.pop(0)
                    chosen.append(rank.pop(0)); count += 1
                    if count == wanted:
                        break
        random_rows = rng.permutation(len(X))
        chosen += [int(i) for i in random_rows if i not in chosen][:40]
        assert len(chosen) == len(set(chosen)) == 180
        packet = [{'candidate_id': f'c{j+1:03}', 'text': train[i]['text']} for j,i in enumerate(chosen)]
        write_rows(DEST/'curator-packet.jsonl', packet)
        s.save(DEST/'curator-map.json', {f'c{j+1:03}':train[i]['row_id'] for j,i in enumerate(chosen)})
        s.save(DEST/'curator-packet-metadata.json', {'candidate_count': 180,
               'words_presented': sum(len(r['text'].split()) for r in packet),
               'selection': '60 film-query round-robin neighbors +80 hard-negative-query neighbors +40 uniform; deduplicated',
               'labels_presented': False, 'source_classes_presented': False,
               'packet_sha256': s.digest(packet), 'evaluation_texts_presented': False})
    if not (EVAL/'embeddings.npy').exists():
        rows = s.jsonl(EVAL/'inputs.jsonl')
        vectors, meta = encode([r['text'] for r in rows])
        assert vectors.shape == (20000, 384) and np.isfinite(vectors).all()
        np.save(EVAL/'embeddings.npy', vectors)
        meta['inputs_sha256'] = s.digest(rows)
        s.save(EVAL/'embedding-config.json', meta)
    print('Prepared frozen protocol,180 label-blind curator texts,20k held-out evaluation.', flush=True)


if __name__ == '__main__':
    prepare()
