"""Independently check accounting and refit representative policies against row receipts."""
from collections import Counter, defaultdict
from functools import lru_cache
import csv
import gzip
import json
import math

import toxic_b_scale_evaluate as evaluation
import numpy as np
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
from proxy_pilot import interval

bound = lru_cache(maxsize=5000)(interval)


def direct_replay(score, indices, row, oracle, gold, costs):
    routed = np.zeros(len(gold), bool)
    if row['execution'] == 'routing':
        routed = score >= float(row['gate'])
        pred = np.zeros_like(oracle)
    else:
        pred = (score >= .5).astype(int)
    paid = routed.copy()
    paid[indices] = True
    pred[paid] = oracle[paid]
    confirmed = int(oracle[paid].sum())
    target = float(row['audit_target'])
    if target:
        draw = int(row['audit_draw'])
        seed = 900000 + int(row['seed']) * 100 + draw
        pos, neg = [np.random.default_rng(np.random.SeedSequence([seed, len(indices), salt])).permutation(
                    np.flatnonzero((~paid) & (pred == v))) for v, salt in [(1, 0), (0, 1)]]
        for fraction in [.05, .2, .5, .8, 1.]:
            left, right = pos[:math.ceil(len(pos)*fraction)], neg[:math.ceil(len(neg)*fraction)]
            low = bound(len(pos), len(left), int(oracle[left].sum()))[0]
            high = bound(len(neg), len(right), int(oracle[right].sum()))[1]
            tp = confirmed + low
            precision = tp/(confirmed+len(pos)) if confirmed+len(pos) else 0.
            recall = tp/(tp+high) if tp+high else 0.
            if min(precision, recall) >= target or fraction == 1.:
                paid[left] = True
                paid[right] = True
                break
    pred[paid] = oracle[paid]
    assert int(paid.sum()) == int(row['paid_rows']) and abs(costs[paid].sum()-float(row['api_cny'])) < 1e-9
    assert np.array_equal(np.bincount(2*gold+pred, minlength=4), [int(row[k]) for k in ('tn', 'fp', 'fn', 'tp')])


def verify():
    out = evaluation.OUT
    baseline = {r['scenario']: r for r in evaluation.read_csv(out/'full-baselines.csv') if r['prompt'] == 'B'}
    locked = json.loads((out/'development-choices.json').read_text())
    original = evaluation.prior_choices()
    lr_settings = json.loads((evaluation.scan.PILOT/'plan.json').read_text())['lr']
    n_runs = n_configs = refits = direct_checks = 0
    for scenario in evaluation.SCENARIOS:
        rows, x, oracle, gold, costs, _, _ = evaluation.load(scenario)
        f = baseline[scenario]
        assert len(rows) == int(f['n']) and abs(costs.sum()-float(f['api_cny'])) < 1e-9
        for method in evaluation.pilot.METHODS:
            dest = out/'evaluation'/scenario/method
            done = json.loads((dest/'complete.json').read_text())
            assert all(evaluation.ab.toxic.sha(dest/k)==v for k,v in done['outputs'].items())
            assert done['evaluator_sha256'] == evaluation.ab.toxic.sha(evaluation.ab.toxic.ROOT/'toxic_b_scale_evaluate.py')
            assert done['data_ids_sha256'] == evaluation.ab.api.digest([r['row_id'] for r in rows])
            assert locked['development_policy_sha256'][method] == evaluation.ab.toxic.sha(out/'evaluation/dev10k'/method/'policies.csv')
            chosen = next(evaluation.spec(r) for r in locked['choices'] if r['method']==method and r['allowed_loss_pp_each']==2)
            test_configs = {chosen, original[method,2], evaluation.DEFAULT}
            test_configs.discard(evaluation.FULL)
            test_configs |= {(b, mode, gate, 0.) for b, mode, gate, _ in test_configs}
            counts, gross = Counter(), defaultdict(lambda: np.zeros(3))
            with np.load(dest/'models.npz') as arrays, gzip.open(dest/'runs.csv.gz', 'rt') as stream:
                score = {}
                for b in {k[0] for k in test_configs}:
                    indices = arrays['train_11'][:b]
                    assert len(set(indices.tolist())) == b
                    model = LogisticRegression(**lr_settings).fit(x[indices], oracle[indices])
                    np.testing.assert_allclose(model.coef_[0], arrays[f'coef_11_{b}'], atol=1e-7)
                    score[b] = model.predict_proba(x)[:, 1]
                    refits += 1
                for row in csv.DictReader(stream):
                    k = evaluation.spec(row)
                    total = sum(int(row[s+'_rows']) for s in ('training','routing','audit','fallback'))
                    paid = sum(float(row[s+'_cny']) for s in ('training','routing','audit','fallback'))
                    assert total == int(row['paid_rows']) <= len(gold) and abs(paid-float(row['api_cny']))<1e-9
                    tp, fp, tn, fn = [int(row[key]) for key in ('tp','fp','tn','fn')]
                    assert tp+fn==int(f['positives']) and fp+tn==len(gold)-int(f['positives'])
                    assert abs(tp/(tp+fp)-float(row['precision']))<1e-12 and abs(tp/(tp+fn)-float(row['recall']))<1e-12
                    saved = 1-paid/float(f['api_cny'])
                    assert abs(saved-float(row['savings']))<1e-10
                    if total==len(gold):
                        assert (tp, fp, tn, fn)==tuple(int(f[v]) for v in ('tp','fp','tn','fn'))
                    counts[k] += 1
                    gross[k] += (paid, float(row['precision']), float(row['recall']))
                    if k in test_configs and row['seed']=='11' and int(row['audit_draw']) in (-1,0,19):
                        direct_replay(score[k[0]], arrays['train_11'][:k[0]], row, oracle, gold, costs)
                        direct_checks += 1
            for row in evaluation.read_csv(dest/'policies.csv'):
                k=evaluation.spec(row)
                assert counts[k]==(100 if k[3] else 5)
                np.testing.assert_allclose(gross[k]/counts[k], [float(row[v]) for v in ('api_cny','precision','recall')], atol=1e-10, rtol=0)
            assert sum(counts.values())==done['runs'] and len(gross)==done['policies']
            n_runs+=done['runs'];n_configs+=done['policies']
    result = {'scenario_method_pairs': len(evaluation.SCENARIOS)*len(evaluation.pilot.METHODS),
              'checked_policy_runs': n_runs, 'checked_policy_summaries': n_configs,
              'independent_refits': refits, 'independent_row_replays': direct_checks, 'additional_api_calls': 0}
    evaluation.ab.save(out/'policy-verification.json',result)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        verify()
