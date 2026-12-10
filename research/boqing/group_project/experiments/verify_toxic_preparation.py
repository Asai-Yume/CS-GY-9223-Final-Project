"""Verify source-to-pool identity, labels, controlled prevalence and text separation."""
from collections import Counter, defaultdict
import json
import tempfile
from pathlib import Path

import toxic_experiment as p
import deepseek_smoke as s
from curation_prepare import canonical


def main():
    source = json.loads((p.SOURCE / 'source-manifest.json').read_text())
    for entry in source['files']:
        assert p.sha(p.SOURCE / entry['file']) == entry['sha256']
    prepared = json.loads((p.DATA / 'prepared.json').read_text())
    for name, digest in prepared['files'].items():
        assert p.sha(p.DATA / name) == digest
    raw = {split: p.read_jsonl(p.SOURCE / (split + '.jsonl')) for split in ['train', 'test']}
    sets, allrows, counts = {}, {}, []
    for setting in p.SETTINGS + [p.EVAL]:
        rows = p.rows_for(setting)
        refs = p.read_jsonl(p.DATA / setting / 'reference-labels.jsonl')
        manifest = json.loads((p.DATA / setting / 'manifest.json').read_text())
        ids = [r['row_id'] for r in rows]
        assert ids == [r['row_id'] for r in refs]
        assert len(set(ids)) == len(rows) == manifest['n']
        assert sum(r['reference_label'] for r in refs) == manifest['positives']
        assert s.digest(refs) == manifest['reference_sha256']
        for row, ref in zip(rows, refs):
            assert set(row) == {'row_id', 'text', 'content_hash'}
            dataset, split, index = row['row_id'].split('/')
            assert dataset == 'toxic_conversations_50k'
            assert split == ('test' if setting == p.EVAL else 'train')
            original = raw[split][int(index)]
            assert row['text'] == original['text']
            assert row['content_hash'] == s.digest(original['text'])
            assert ref['reference_label'] == original['label']
            if row['row_id'] in allrows:
                assert allrows[row['row_id']] == row
            allrows[row['row_id']] = row
        if setting.startswith('p1pct'):
            assert manifest['positives'] * 100 == manifest['n']
        if setting.startswith('p0p1pct'):
            assert manifest['positives'] * 1000 == manifest['n']
        sets[setting] = set(ids)
        counts.append({'setting': setting, 'n': len(rows), 'positives': manifest['positives']})
    for setting in p.SETTINGS:
        assert sets[setting] <= sets['natural/all-train']
        assert sets[setting].isdisjoint(sets[p.EVAL])
    for level in ['p1pct', 'p0p1pct']:
        assert sets[level + '/10k'] < sets[level + '/40k']
    assert len(allrows) == 69880
    assert len({canonical(r['text']) for r in allrows.values()}) == 69880
    groups = defaultdict(set)
    for r in raw['train']:
        groups[canonical(r['text'])].add(r['label'])
    conflict_count = sum(len(labels) > 1 for labels in groups.values())
    # Regression check for a real comment-reader failure; preserve U+2028/U+0085.
    example = [{'text': 'alpha\u2028beta\u0085gamma', 'label': 1}, {'text': 'second', 'label': 0}]
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / 'rows.jsonl'
        path.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in example))
        assert p.read_jsonl(path) == example
    result = {'at_utc': s.now(), 'passed': True, 'settings': counts,
              'unique_query_rows': 49880, 'independent_evaluation_rows': 20000,
              'source_duplicate_train_text_groups_with_conflicting_labels': conflict_count,
              'duplicate_policy': 'Retain first in frozen seeded order, independent of label value.',
              'unicode_jsonl_regression': 'passed',
              'checks': ['source hashes', 'original text/ID/label matches', 'input label isolation',
                         'nested settings', 'controlled prevalence', 'query/evaluation text separation']}
    s.save(p.DATA / 'verification.json', result)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
