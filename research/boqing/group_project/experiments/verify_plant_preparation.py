"""Check prepared plant inputs against original parquet records and old pools."""
import hashlib
import json
import sys
from pathlib import Path

sys.path[:0] = ['/private/tmp/de-pilot-libs', '/private/tmp/de-pilot-ml']
import pyarrow.parquet as pq

import deepseek_smoke as s
from curation_prepare import canonical, title_of

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'artifacts/dbpedia-plant-preparation-v1'


def main():
    plan = json.loads((OUT / 'plan.json').read_text())
    prepared = json.loads((OUT / 'prepared.json').read_text())
    for name, expected in prepared['files'].items():
        assert hashlib.sha256((OUT / name).read_bytes()).hexdigest() == expected, name
    prior = {}
    for name, expected in plan['prior_inputs'].items():
        path = ROOT / name
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected
        prior.update({r['row_id']: r for r in s.jsonl(path)})
    assert len(prior) == 90575
    tables = {}
    for split in ['train', 'test']:
        path = ROOT / f'data/dbpedia-{split}.parquet'
        assert hashlib.sha256(path.read_bytes()).hexdigest() == plan['source_hashes'][split]
        table = pq.read_table(path)
        names = json.loads(table.schema.metadata[b'huggingface'])['info']['features']['label']['names']
        assert names[10] == 'Plant'
        tables[split] = table.to_pydict()
    expected_counts = {'p1pct/10k': (10000, 100), 'p1pct/50k': (50000, 500),
                       'p0p1pct/10k': (10000, 10), 'p0p1pct/50k': (50000, 50),
                       'evaluation-20k-p1pct': (20000, 200)}
    pools, labels, allrows = {}, {}, {}
    for name, (n, positives) in expected_counts.items():
        rows = s.jsonl(OUT / name / 'inputs.jsonl')
        refs = s.jsonl(OUT / name / 'reference-labels.jsonl')
        manifest = json.loads((OUT / name / 'manifest.json').read_text())
        ids = [r['row_id'] for r in rows]
        assert len(rows) == len(set(ids)) == len(refs) == n
        assert ids == [r['row_id'] for r in refs]
        assert sum(r['reference_label'] for r in refs) == positives
        assert s.digest(rows) == manifest['inputs_sha256']
        assert s.digest(refs) == manifest['reference_sha256']
        for row, ref in zip(rows, refs):
            assert set(row) == {'row_id', 'text', 'content_hash'}
            dataset, split, index = row['row_id'].split('/')
            assert dataset == 'dbpedia14'
            assert split == ('test' if name.startswith('evaluation') else 'train')
            raw, i = tables[split], int(index)
            assert row['text'] == f"Title: {raw['title'][i]}\nDescription: {raw['content'][i]}"
            assert row['content_hash'] == s.digest(row['text'])
            assert ref['reference_label'] == int(raw['label'][i] == 10)
            assert ref['source_label'] == raw['label'][i]
            assert ref['source_class'] == names[raw['label'][i]]
            if row['row_id'] in allrows:
                assert allrows[row['row_id']] == row
            allrows[row['row_id']] = row
        pools[name] = set(ids)
        labels[name] = {r['row_id']: r['reference_label'] for r in refs}
    for prevalence in ['p1pct', 'p0p1pct']:
        assert pools[f'{prevalence}/10k'] < pools[f'{prevalence}/50k']
    for size in ['10k', '50k']:
        for value in [0, 1]:
            one = {i for i, y in labels[f'p1pct/{size}'].items() if y == value}
            rare = {i for i, y in labels[f'p0p1pct/{size}'].items() if y == value}
            assert (rare < one) if value else (one < rare)
    query = pools['p1pct/50k'] | pools['p0p1pct/50k']
    assert len(query) == 50450
    assert query.isdisjoint(pools['evaluation-20k-p1pct'])
    assert len(allrows) == 70450 and set(allrows).isdisjoint(prior)
    for normalize in [lambda r: canonical(r['text']), lambda r: title_of(r['text'])]:
        new_values = {normalize(r) for r in allrows.values()}
        assert len(new_values) == len(allrows)
        assert new_values.isdisjoint(normalize(r) for r in prior.values())
    result = {'verified_at_utc': s.now(), 'passed': True,
              'original_parquet_row_matches': len(allrows), 'prior_unique_rows_checked': len(prior),
              'unique_query_rows': len(query), 'independent_evaluation_rows': 20000,
              'checks': ['file hashes', 'original source text/IDs/classes', 'input label isolation',
                         'nested sizes', 'controlled prevalence', 'evaluation/query separation',
                         'prior/new separation by ID, normalized text and title'],
              'api_calls': 0, 'quality_or_cost_results': False}
    s.save(OUT / 'verification.json', result)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
