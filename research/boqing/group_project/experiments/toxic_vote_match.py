"""Match MTEB comments to the Google release of the original Civil Comments votes."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import toxic_experiment as study
import pyarrow.parquet as parquet

OUT = study.ROOT / 'artifacts/toxic-deep-dive-v1'
NATURAL = 'natural/all-train'
SOURCE_REVISION = 'f2970eb3a55777454c94069077cc8d9b5866312d'
SHARDS = {
    'train-00000-of-00002.parquet': 'c20f01c3aecbdd942886cacb0ee67e995df33bc712a622fde75927ed3d6ccefe',
    'train-00001-of-00002.parquet': 'a76af69d7b24758bc38b196bc422d4767935c1dd7d3c1465554649c546d99ccb',
    'validation-00000-of-00001.parquet': '2e0eb65474e7e1290df8689fc93eea783160c898c09ae15382c0a9662367bd03',
    'test-00000-of-00001.parquet': '410f803ff161e7c4ba005db7de5b444cac413f4861bf056b0fd69d670d75aa08',
}
VOTES = ['toxicity', 'severe_toxicity', 'obscene', 'threat', 'insult', 'identity_attack', 'sexual_explicit']


def match(directory):
    rows = study.rows_for(NATURAL)
    target = {r['text']: r['row_id'] for r in rows}
    assert len(target) == len(rows)
    matches = Counter()
    evidence = {}
    source_rows = {}
    for shard, digest in SHARDS.items():
        path = directory / shard
        assert study.sha(path) == digest, shard
        offset = 0
        for batch in parquet.ParquetFile(path).iter_batches(batch_size=32768, columns=['text', *VOTES]):
            for index, original in enumerate(batch.column('text').to_pylist()):
                # Upstream MTEB applies strip() when it creates the public binary task.
                row_id = target.get(original.strip())
                if row_id is None:
                    continue
                matches[row_id] += 1
                if matches[row_id] == 1:
                    evidence[row_id] = {'shard': shard, 'source_index': offset + index,
                                        **{name: batch.column(name)[index].as_py() for name in VOTES}}
                else:
                    evidence.pop(row_id, None)
            offset += len(batch)
        source_rows[shard] = offset
    reference = {r['row_id']: r['reference_label']
                 for r in study.read_jsonl(study.DATA / NATURAL / 'reference-labels.jsonl')}
    matched_rows = []
    for row in rows:
        row_id = row['row_id']
        count = matches[row_id]
        status = {0: 'unmatched', 1: 'unique'}.get(count, 'ambiguous')
        result = {'row_id': row_id, 'content_hash': row['content_hash'], 'source_matches': count,
                  'status': status, 'reference_label': reference[row_id]}
        if status == 'unique':
            result.update(evidence[row_id])
            assert 0 <= result['toxicity'] <= 1
            result['threshold_agrees'] = int(int(result['toxicity'] >= .5) == reference[row_id])
        matched_rows.append(result)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'vote-matches.csv'
    with path.with_suffix('.tmp').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=[
            'row_id', 'content_hash', 'status', 'source_matches', 'reference_label',
            'shard', 'source_index', *VOTES, 'threshold_agrees'])
        writer.writeheader()
        writer.writerows(matched_rows)
    path.with_suffix('.tmp').replace(path)
    manifest = {
        'dataset': 'google/civil_comments', 'revision': SOURCE_REVISION, 'sha256': SHARDS,
        'source_rows': source_rows, 'pool': NATURAL, 'query_rows': len(rows),
        'matching': 'Compare full text after the source preparation strip(). Exclude multi-match texts from vote analyses regardless of labels.',
        'status': dict(Counter(r['status'] for r in matched_rows)),
        'unique_binary_mismatches': sum(r.get('threshold_agrees') == 0 for r in matched_rows),
        'matches_sha256': study.sha(path),
    }
    (OUT / 'vote-provenance.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(manifest['status']), 'binary mismatches', manifest['unique_binary_mismatches'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('parquet_directory', type=Path)
    match(parser.parse_args().parquet_directory)
