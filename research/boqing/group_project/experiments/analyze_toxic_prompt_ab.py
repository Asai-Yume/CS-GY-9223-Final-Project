"""Evaluate paired API responses using MTEB labels that the model did not receive."""
from collections import Counter, defaultdict
import csv
import json

import toxic_prompt_ab as ab
import numpy as np
from scan_toxic import cost_for


def paired_metrics(rows):
    counts = np.zeros((2, 2, 2), dtype=int)
    for row in rows:
        counts[row['reference'], row['A'], row['B']] += 1
    n = int(counts.sum())
    rng = np.random.default_rng(ab.BOOTSTRAP_SEED)
    bootstrap = rng.multinomial(n, counts.ravel() / n, size=20000).reshape(-1, 2, 2, 2)
    draws = np.concatenate((counts[None], bootstrap))
    scores, estimates = {}, {}
    for arm, other_axis in [('A', 3), ('B', 2)]:
        tables = draws.sum(axis=other_axis)
        tn, fp, fn, tp = [tables[:, y, pred] for y, pred in [(0, 0), (0, 1), (1, 0), (1, 1)]]
        scores[arm] = {'precision': tp / (tp + fp), 'recall': tp / (tp + fn), 'fpr': fp / (tn + fp)}
        estimates[arm] = {k: int(v[0]) for k, v in [('tp', tp), ('fp', fp), ('fn', fn), ('tn', tn)]}
        estimates[arm].update({key: float(series[0]) for key, series in scores[arm].items()})
    differences = {}
    for key in scores['A']:
        difference = scores['B'][key] - scores['A'][key]
        differences[key] = {'B_minus_A': float(difference[0]),
                            'paired_95pct_ci': np.quantile(difference[1:], [.025, .975]).tolist()}
    return estimates, differences, {
        'corrected_false_positives': int(counts[0, 1, 0]), 'introduced_false_positives': int(counts[0, 0, 1]),
        'lost_true_positives': int(counts[1, 1, 0]), 'recovered_true_positives': int(counts[1, 0, 1]),
    }


def evaluate():
    rows, order = ab.prepare()
    gold = {r['row_id']: r['reference_label'] for r in
            ab.toxic.read_jsonl(ab.toxic.DATA / ab.POOL / 'reference-labels.jsonl')}
    with (ab.toxic.ROOT / 'artifacts/toxic-deep-dive-v1/vote-matches.csv').open() as stream:
        votes = {r['row_id']: r for r in csv.DictReader(stream)}
    accounting = {arm: Counter() for arm in ab.ARMS}
    models = {arm: Counter() for arm in ab.ARMS}
    fingerprints = {arm: Counter() for arm in ab.ARMS}
    vote_groups = defaultdict(Counter)
    matched_ids = set()
    used_files = set()
    pairs = []
    for row, first in zip(rows, order):
        row_id = row['row_id']
        human = votes[row_id]
        assert int(human['reference_label']) == gold[row_id] and human['content_hash'] == row['content_hash']
        pair = {'row_id': row_id, 'reference': gold[row_id], 'human_vote_share': human['toxicity'], 'first': first}
        for arm in ab.ARMS:
            request_hash = ab.api.digest(ab.payload(row, arm))
            if arm == 'A':
                old = json.loads((ab.toxic.OUT / 'cache' / (request_hash + '.json')).read_text())
                assert old['request_hash'] == request_hash and old['content_hash'] == row['content_hash']
                assert old['row_id'] == row_id
                pair['prior_A'] = ab.api.inspect_response(ab.toxic.label_response(old))['prediction']
            paths = [p for p in ab.attempt_paths(row, arm) if p.is_file()]
            if not paths:
                raise ValueError(f'Missing requests for {row_id}, arm {arm}.')
            pair[arm] = None
            pair[arm + '_response_id'] = ''
            for path in paths:
                used_files.add(path)
                record = json.loads(path.read_text())
                assert (record['request_hash'], record['arm'], record['row_id'], record['content_hash']) == (
                    request_hash, arm, row_id, row['content_hash'])
                accounting[arm]['attempts'] += 1
                raw = record.get('response')
                if raw is None or 'usage' not in raw:
                    accounting[arm]['unknown_usage_attempts'] += 1
                else:
                    assert raw['id'] not in matched_ids
                    matched_ids.add(raw['id'])
                    accounting[arm]['known_cost_cny'] += cost_for(raw)[0]
                    for key in ('prompt_tokens', 'completion_tokens', 'prompt_cache_hit_tokens', 'prompt_cache_miss_tokens'):
                        accounting[arm][key] += raw['usage'][key]
                    models[arm][raw['model']] += 1
                    fingerprints[arm][str(raw.get('system_fingerprint'))] += 1
                pred = ab.prediction(record)
                if pred is not None:
                    assert pair[arm] is None
                    pair[arm] = pred
                    pair[arm + '_response_id'] = raw['id']
            if pair[arm] is None and len(paths) < ab.MAX_ATTEMPTS:
                raise ValueError(f'Unfinished retry for {row_id}, arm {arm}.')
        if all(pair[arm] is not None for arm in ab.ARMS):
            if human['status'] == 'unique':
                share = float(human['toxicity'])
                group = 'zero' if share == 0 else 'minority' if share < .5 else '50_to_below_75' if share < .75 else '75_to_100'
            else:
                group = 'ambiguous_source_match'
            band = vote_groups[group]
            band['n'] += 1
            band['A_yes'] += pair['A']
            band['B_yes'] += pair['B']
            band['yes_to_no'] += int(pair['A'] == 1 and pair['B'] == 0)
            band['no_to_yes'] += int(pair['A'] == 0 and pair['B'] == 1)
        pairs.append(pair)
    assert set((ab.OUT / 'attempts').rglob('*.json')) == used_files
    paired = [r for r in pairs if all(r[a] is not None for a in ab.ARMS)]
    estimates, changes, flips = paired_metrics(paired)
    with (ab.OUT / 'paired-predictions.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(pairs[0]))
        writer.writeheader()
        writer.writerows(pairs)
    summary = {
        'sample_size': len(pairs), 'sample_positives': sum(r['reference'] for r in pairs),
        'valid_pairs': len(paired), 'paired_positives': sum(r['reference'] for r in paired),
        'missing_by_arm': {a: sum(r[a] is None for r in pairs) for a in ab.ARMS},
        'metrics': estimates, 'differences': changes, 'flips': flips, 'groups_by_vote_share': vote_groups,
        'prior_A_vs_live_A_disagreements': sum(r['prior_A'] != r['A'] for r in pairs if r['A'] is not None),
        'cost_and_usage': accounting, 'response_models': models, 'system_fingerprints': fingerprints,
        'plan_sha256': ab.toxic.sha(ab.OUT / 'plan.json'),
    }
    ab.save(ab.OUT / 'results.json', summary)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    evaluate()
