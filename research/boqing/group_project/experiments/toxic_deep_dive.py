"""Offline analysis of votes, discovery, training labels and routing on Toxic Conversations."""
import csv
from collections import Counter
import hashlib
import json

import toxic_experiment as study
import deepseek_smoke as smoke
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

from curation_study import audit_output
from proxy_pilot import metrics
from scan_toxic import read_cache
from toxic_vote_match import NATURAL, OUT, VOTES

METHODS = ('random', 'nearest_neighbor')
GATES = (.03, .10, .30, .50)
BANDS = ('0%', '(0%, 25%)', '[25%, 50%)', '50%', '(50%, 75%)', '[75%, 100%)', '100%')
NUMERIC_METRICS = ('precision', 'recall', 'f1', 'average_precision')


def records(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def write_csv(name, data):
    path = OUT / name
    temporary = path.with_suffix('.tmp')
    with temporary.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)
    temporary.replace(path)


def vote_band(value):
    if value == 0:
        return BANDS[0]
    if value < .25:
        return BANDS[1]
    if value < .5:
        return BANDS[2]
    if value == .5:
        return BANDS[3]
    if value < .75:
        return BANDS[4]
    if value < 1:
        return BANDS[5]
    return BANDS[6]


def vote_diagnosis(rows, oracle, gold):
    provenance = json.loads((OUT / 'vote-provenance.json').read_text())
    assert study.sha(OUT / 'vote-matches.csv') == provenance['matches_sha256']
    joined = records(OUT / 'vote-matches.csv')
    assert len(joined) == len(rows) == len(oracle) == len(gold)
    band_counts = {band: Counter() for band in BANDS}
    overlap = {name: Counter() for name in VOTES[1:]}
    errors = {status: Counter() for status in ['unique', 'ambiguous', 'unmatched']}
    examples = {}
    for row, record, yes, ref in zip(rows, joined, oracle, gold):
        assert row['row_id'] == record['row_id'] and row['content_hash'] == record['content_hash']
        assert ref == int(record['reference_label'])
        outcome = {(0, 0): 'tn', (0, 1): 'fp', (1, 0): 'fn', (1, 1): 'tp'}[int(ref), int(yes)]
        errors[record['status']][outcome] += 1
        if record['status'] != 'unique':
            continue
        v = float(record['toxicity'])
        assert int(v >= .5) == ref and record['threshold_agrees'] == '1'
        band = vote_band(v)
        counts = band_counts[band]
        counts['n'] += 1
        counts['deepseek_yes'] += int(yes)
        counts[outcome] += 1
        if ref == 0:
            for name in overlap:
                if record[name] == '':
                    overlap[name]['missing'] += 1
                    continue
                group = 'some' if float(record[name]) > 0 else 'zero'
                overlap[name][group] += 1
                overlap[name][group + '_yes'] += int(yes)
        if outcome in ('fp', 'fn'):
            # Stable text examples within each vote band and error type.
            rank = hashlib.sha256(('toxic-review-v1/' + row['row_id']).encode()).hexdigest()
            examples.setdefault((band, outcome), []).append((rank, {
                'band': band, 'error': outcome, 'row_id': row['row_id'],
                'human_toxicity': v, 'original': row['text']}))
    bands = [{'band': band, 'n': c['n'], 'deepseek_yes': c['deepseek_yes'],
              'yes_rate': c['deepseek_yes'] / c['n'], **{k: c[k] for k in ('fp', 'fn', 'tp', 'tn')}}
             for band, c in band_counts.items()]
    write_csv('vote-bands.csv', bands)
    cues = [{'attribute': name, 'any_attribute_vote_n': c['some'], 'any_vote_ds_yes': c['some_yes'],
             'zero_attribute_votes_n': c['zero'], 'zero_votes_ds_yes': c['zero_yes'], 'missing': c['missing']}
            for name, c in overlap.items()]
    write_csv('reference-negative-attributes.csv', cues)
    sampled = [row for group in examples.values() for _, row in sorted(group, key=lambda pair: pair[0])[:4]]
    write_csv('illustrative-errors.csv', sampled)
    return {'source_join': provenance, 'confusion_by_match_status': errors, 'vote_bands': bands,
            'overlapping_attributes_among_reference_negatives': cues}


def label_ablation(directory, rows, oracle, gold, models, test_x, test_y):
    matrix = np.load(directory / 'embeddings.npy', mmap_mode='r')
    assert matrix.shape == (len(rows), 384)
    assert json.loads((directory / 'embedding-config.json').read_text())['inputs_sha256'] == smoke.digest(rows)
    settings = json.loads((study.OUT / 'plan.json').read_text())['lr']
    fits = []
    for method in METHODS:
        for seed in study.SEEDS:
            prefix = f'{method}_{seed}'
            selected = models[prefix + '_train']
            for label_source, labels in [('DeepSeek', oracle), ('dataset', gold)]:
                model = LogisticRegression(**settings).fit(matrix[selected], labels[selected])
                score = model.predict_proba(test_x)[:, 1]
                if label_source == 'DeepSeek':
                    np.testing.assert_allclose(score, models[prefix + '_test_score'], rtol=1e-8, atol=1e-8)
                fixed = metrics((score >= .5).astype(int), test_y)
                fits.append({'method': method, 'seed': seed, 'label_source': label_source,
                             'training_positives': int(labels[selected].sum()), 'evaluation_n': len(test_y),
                             **fixed, 'average_precision': float(average_precision_score(test_y, score))})
    write_csv('paired-training-labels.csv', fits)
    summaries = []
    for method in METHODS:
        for source in ('DeepSeek', 'dataset'):
            group = [r for r in fits if r['method'] == method and r['label_source'] == source]
            assert len(group) == 5
            summaries.append({'method': method, 'labels': source,
                              **{k: float(np.mean([r[k] for r in group])) for k in NUMERIC_METRICS}})
    return summaries


def gate_diagnosis(oracle, gold, costs, models, saved_runs):
    saved = {(int(r['model_seed']), int(r['audit_replicate'])): r for r in saved_runs
             if r['execution'] == 'score_routing' and r['primary'] == 'True' and r['method'] == 'nearest_neighbor'}
    runs = []
    for seed in study.SEEDS:
        prefix = f'nearest_neighbor_{seed}'
        train = models[prefix + '_train']
        trained = np.zeros(len(gold), dtype=bool)
        trained[train] = True
        for gate in GATES:
            route = (~trained) & (models[prefix + '_score'] >= gate)
            initial = np.flatnonzero(trained | route)
            prediction = np.zeros(len(gold), dtype=int)
            prediction[initial] = oracle[initial]
            training_cny = float(costs[train].sum())
            routing_cny = float(costs[route].sum())
            for rep in range(20):
                info, output, paid = audit_output(prediction, initial, oracle, gold, costs,
                                                   900000 + seed * 100 + rep, len(train))
                assert not np.any((output == 1) & (oracle == 0))
                final = metrics(output, gold)
                total = info['logical_api_cost_cny']
                if gate == .03:
                    original = saved[seed, rep]
                    assert int(paid.sum()) == int(original['unique_oracle_labels'])
                    assert abs(total - float(original['api_cost_cny'])) < 1e-10
                    assert all(final[k] == int(original['final_reference_' + k]) for k in ('tp', 'fp', 'fn', 'tn'))
                runs.append({'gate': gate, 'seed': seed, 'audit_draw': rep, 'routing_rows': int(route.sum()),
                             'audit_rows': info['audit_labels'], 'fallback_rows': info['fallback_remaining_labels'],
                             'paid_rows': int(paid.sum()), 'census': int(paid.all()), 'audit_pass': int(info['audit_pass']),
                             'cost_cny': total, 'savings': info['api_savings_fraction'],
                             'training_cny': training_cny, 'routing_cny': routing_cny,
                             'audit_fallback_cny': total - training_cny - routing_cny,
                             'precision': final['precision'], 'recall': final['recall'],
                             'gold_pass': int(final['precision'] >= .90 and final['recall'] >= .90)})
    write_csv('routing-replays.csv', runs)
    summaries = []
    for gate in GATES:
        group = [r for r in runs if r['gate'] == gate]
        assert len(group) == 100
        keys = ['routing_rows', 'audit_rows', 'fallback_rows', 'paid_rows', 'cost_cny',
                'training_cny', 'routing_cny', 'audit_fallback_cny', 'savings', 'precision', 'recall']
        summaries.append({'gate': gate, **{k: float(np.mean([r[k] for r in group])) for k in keys},
                          **{k: sum(r[k] for r in group) for k in ['audit_pass', 'census', 'gold_pass']}})
    return summaries


def analyze():
    cache = read_cache()
    eval_dir = study.OUT / study.EVAL
    eval_rows = study.rows_for(study.EVAL)
    eval_reference = study.read_jsonl(study.DATA / study.EVAL / 'reference-labels.jsonl')
    assert [r['row_id'] for r in eval_reference] == [r['row_id'] for r in eval_rows]
    eval_x = np.load(eval_dir / 'embeddings.npy', mmap_mode='r')
    assert study.sha(eval_dir / 'embeddings.npy') == json.loads((eval_dir / 'embedding-config.json').read_text())['vectors_sha256']
    eval_y = np.array([entry['reference_label'] for entry in eval_reference])
    assert len(eval_y) == 20000 and eval_y.sum() == 1649
    results = {'new_model_api_calls': 0, 'study': 'retrospective diagnostic on existing pools',
               'gates': list(GATES), 'settings': [], 'standalone_evaluation': study.EVAL}
    acquisitions = []
    for setting in study.SETTINGS:
        directory = study.OUT / setting
        rows = study.rows_for(setting)
        source = study.read_jsonl(study.DATA / setting / 'reference-labels.jsonl')
        assert [r['row_id'] for r in source] == [r['row_id'] for r in rows]
        gold = np.array([r['reference_label'] for r in source])
        responses = [cache[r['row_id']] for r in rows]
        oracle = np.array([r['prediction'] for r in responses])
        costs = np.array([r['cost_cny'] for r in responses])
        confusion = metrics(oracle, gold)
        stored_scan = json.loads((directory / 'full-scan-summary.json').read_text())
        assert confusion == stored_scan['reference_metrics'] and abs(costs.sum() - stored_scan['total_cost_cny']) < 1e-9
        model_log = {(r['method'], int(r['seed'])): r for r in records(directory / 'model-diagnostics.csv')}
        saved_runs = records(directory / 'policy-runs.csv')
        primary = [i for i, r in enumerate(saved_runs) if r['execution'] == 'score_routing' and r['primary'] == 'True']
        with np.load(directory / 'policy-masks.npz') as masks:
            assert len(primary) == 200
            assert not np.any(masks['output'][primary] & ~np.packbits(oracle == 1))
        methods = {}
        with np.load(directory / 'models.npz') as models:
            for method in METHODS:
                subset = []
                for seed in study.SEEDS:
                    selected = models[f'{method}_{seed}_train']
                    acq = metrics(oracle[selected], gold[selected])
                    assert len(set(selected)) == 1000
                    logged = model_log[method, seed]
                    assert int(logged['training_oracle_positives']) == acq['tp'] + acq['fp']
                    assert int(logged['training_reference_positives']) == acq['tp'] + acq['fn']
                    item = {'setting': setting, 'method': method, 'seed': seed,
                            'ds_yes': acq['tp'] + acq['fp'], 'dataset_yes': acq['tp'] + acq['fn'],
                            'agreed_yes': acq['tp'], 'false_anchors': acq['fp'], 'ds_missed': acq['fn']}
                    subset.append(item)
                    acquisitions.append(item)
                rs = [saved_runs[i] for i in primary if saved_runs[i]['method'] == method]
                paired_costs = [float(r['api_cost_cny']) for r in rs]
                methods[method] = {
                    **{k: float(np.mean([r[k] for r in subset])) for k in ('ds_yes', 'dataset_yes', 'agreed_yes', 'false_anchors', 'ds_missed')},
                    'seed_range_agreed_yes': [min(r['agreed_yes'] for r in subset), max(r['agreed_yes'] for r in subset)],
                    **{k: float(np.mean([float(r[k]) for r in rs])) for k in (
                        'routing_labels', 'audit_labels', 'fallback_labels', 'unique_oracle_labels',
                        'training_cost_cny', 'routing_cost_cny', 'audit_cost_cny', 'fallback_cost_cny',
                        'final_reference_precision', 'final_reference_recall')},
                    'cost_cny': float(np.mean(paired_costs)),
                    **{k: sum(r[k] == 'True' for r in rs) for k in ('audit_pass', 'oracle_quality_pass', 'reference_quality_pass')},
                }
            if setting == NATURAL:
                assert len(cache) == len(rows) == 49880
                assert {r['text'] for r in rows}.isdisjoint(r['text'] for r in eval_rows)
                for row, response, yes in zip(rows, responses, oracle):
                    assert row['content_hash'] == response['content_hash']
                    assert response['request_hash'] == smoke.digest(study.request_for(row))
                    assert smoke.inspect_response(study.label_response(response))['prediction'] == yes
                results['votes'] = vote_diagnosis(rows, oracle, gold)
                results['label_ablation'] = label_ablation(directory, rows, oracle, gold, models, eval_x, eval_y)
                results['gate_ablation'] = gate_diagnosis(oracle, gold, costs, models, saved_runs)
        results['settings'].append({'setting': setting, 'n': len(rows), 'gold_yes': int(gold.sum()),
                                    'ds_yes': int(oracle.sum()), 'full': confusion, 'full_cost_cny': float(costs.sum()),
                                    'methods': methods, 'observed_subset_runs': len(primary)})
    write_csv('training-examples.csv', acquisitions)
    temporary = OUT / 'summary.tmp'
    temporary.write_text(json.dumps(results, indent=2, allow_nan=False) + '\n')
    temporary.replace(OUT / 'summary.json')
    print('Checked', len(acquisitions), 'acquisitions, 10 paired label comparisons and 400 routing replays.')


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        analyze()
