"""Replay the frozen NN film policy at 0.1% reference prevalence at three table sizes."""
import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from controlled import TABLE_SEEDS
from ledger import csvout
from prepare import OUT
from replay import SEEDS, bench, gettable
from token_costs import BUCKETS, load_usage


SIZES = (10_000, 50_000, 100_000)
BUDGET = 1_000
HOURLY_CNY = 5


def nested_tables(gold, table_seed):
    # Reproduce the published 100k draw in stress.py, including its row order.
    rng = np.random.default_rng(table_seed)
    pos = rng.choice(np.flatnonzero(gold), 100, replace=False)
    neg = rng.choice(np.flatnonzero(gold == 0), 99_900, replace=False)
    parent = rng.permutation(np.concatenate((pos, neg)))
    # Prefixes of each shuffled stratum give nested membership. Independently
    # shuffling each child prevents class or source ordering from reaching LR.
    child_rng = np.random.default_rng([table_seed, 1])
    pos = child_rng.permutation(pos)
    neg = child_rng.permutation(neg)
    for size in SIZES[:-1]:
        matches = size // 1_000
        selected = np.concatenate((pos[:matches], neg[:size - matches]))
        yield np.random.default_rng([table_seed, size]).permutation(selected)
    yield parent


def check_anchor(row, archived, table_hash):
    assert archived['index_sha256'] == table_hash
    exact = ['labels', 'certified', 'final_tp', 'final_fp', 'final_fn', 'final_tn',
             'training_labels', 'routing_labels', 'audit_labels', 'fallback_labels',
             *BUCKETS, *('full_' + key for key in BUCKETS)]
    for key in exact:
        assert str(row[key]) == archived[key], (key, row[key], archived[key])


def paired_result(proxy, full, table_seed, table_hash):
    stages = ('training', 'routing', 'audit', 'fallback')
    assert sum(proxy[stage + '_labels'] for stage in stages) == proxy['labels']
    assert full['labels'] == full['n']
    output = dict(n=proxy['n'], gold_positives=proxy['gold_positives'],
                  oracle_positives=proxy['oracle_positives'], table_seed=table_seed,
                  seed=proxy['seed'], index_sha256=table_hash, training_budget=BUDGET)
    for key in ('training_positives', 'labels', 'certified', 'cold_embedding_seconds',
                'local_policy_seconds', 'raw_lr_precision', 'raw_lr_recall'):
        output[key] = proxy[key]
    for stage in stages:
        output[stage + '_labels'] = proxy[stage + '_labels']
        output[stage + '_api_cny'] = proxy['standard_' + stage + '_cny']
    for prefix, run in (('proxy_', proxy), ('full_', full)):
        for key in ('tp', 'fp', 'fn', 'tn', 'precision', 'recall'):
            output[prefix + key] = run['final_' + key]
        for key in BUCKETS:
            output[prefix + key] = run[key]
        output[prefix + 'api_cny'] = run['standard_api_cny']
    local = HOURLY_CNY * (proxy['cold_embedding_seconds'] + proxy['local_policy_seconds']) / 3600
    output['local_cny'] = local
    output['proxy_total_cny'] = proxy['standard_api_cny'] + local
    output['full_total_cny'] = full['standard_api_cny']
    output['within_one_pp'] = all(proxy['final_' + metric] >= full['final_' + metric] - .01 - 1e-12
                                  for metric in ('precision', 'recall'))
    return output


def run(destination):
    vectors, gold, labels, fees, query_vector, embedding_seconds = gettable('new/film', 'deepseek')
    tokens = load_usage('new/film', fees)
    results = []
    for table_seed in TABLE_SEEDS:
        previous = np.array([], dtype=int)
        for indices in nested_tables(gold, table_seed):
            size = len(indices)
            assert len(np.unique(indices)) == size and gold[indices].sum() == size // 1_000
            assert np.isin(previous, indices).all()
            previous = indices
            fingerprint = hashlib.sha256(indices.astype('<i8').tobytes()).hexdigest()
            x, y, z = vectors[indices], gold[indices], labels[indices]
            c, usage = fees[indices], tokens[indices]
            for seed in SEEDS:
                rows = bench(x, y, z, c, query_vector, embedding_seconds * size / len(gold),
                             'film-size', 'deepseek', seed, budgets=(BUDGET,), methods=('nn',),
                             row_tokens=usage)
                by_name = {row['method']: row for row in rows}
                if size == SIZES[-1]:
                    path = OUT / 'replays-v2' / f'stress-film-0.001-{table_seed}-deepseek-{seed}.csv'
                    with path.open() as handle:
                        anchor = {r['method']: r for r in csv.DictReader(handle)}
                    for method in ('S1', 'S6-lean'):
                        check_anchor(by_name[method], anchor[method], fingerprint)
                results.append(paired_result(by_name['S6-lean'], by_name['S1'], table_seed, fingerprint))
            print(f'table seed {table_seed}, {size:,} rows complete', flush=True)
    assert len(results) == len(SIZES) * len(SEEDS) * len(TABLE_SEEDS)
    destination.mkdir(parents=True, exist_ok=True)
    csvout(destination / 'film-size-runs.csv', results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUT.parent / 'film-size-deepseek-v1')
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.output)
