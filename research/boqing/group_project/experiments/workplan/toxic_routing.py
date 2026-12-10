"""Develop and confirm Toxic routing gates using the frozen J5 oracle cache."""
import argparse
import csv
from dataclasses import dataclass
import json
import time

import numpy as np
from threadpoolctl import threadpool_limits

from datasets import ART, jl
from ledger import csvout
from policies import Oracle, PHASE, audit, discover, fit, quality
from prepare import digest, save
from replay import SEEDS, gettable
from token_costs import BUCKETS, fixed_cost, load_usage


DEST = ART / 'toxic-routing-j5-v1'
CONFIRM_SEEDS = (*SEEDS, 83, 97, 109, 131, 149)
LOCAL_CNY_PER_SECOND = 5 / 3600
TRAINING_BUDGET = 1000


@dataclass(frozen=True)
class Gate:
    low: float | None = None
    high: float | None = None

    @property
    def family(self):
        if self.low is None:
            return 'full'
        return 'one-sided' if self.high is None else 'two-sided'

    @property
    def key(self):
        if self.low is None:
            return 'full'
        lower = f'low-{self.low:.3f}'
        return lower if self.high is None else f'{lower}-high-{self.high:.2f}'


FULL = Gate()
ORIGINAL = Gate(.03)
LOW = [step / 1000 for step in range(5, 301, 5)] + [.35, .40, .45, .50]
GRID = [FULL] + [Gate(low, high) for low in LOW for high in (None, .60, .75, .90, .97)]
BY_KEY = {gate.key: gate for gate in GRID}


def split_indices():
    source = jl(ART / 'toxic-conversations-preparation-v1/natural/all-train/inputs.jsonl')
    positions = {row['row_id']: (idx, row['content_hash']) for idx, row in enumerate(source)}
    assert len(source) == len(positions) == len({row['content_hash'] for row in source}) == 49880
    parts = {'full': np.arange(len(source))}
    for split, size in [('dev10k', 10000), ('holdout', 38642)]:
        path = ART / 'toxic-b-scale-v1' / f'observations-{split}.csv'
        indices = []
        with path.open(newline='') as stream:
            for row in csv.DictReader(stream):
                idx, text_hash = positions[row['row_id']]
                assert text_hash == row['content_hash'] and row['pilot_reuse'] == '0'
                indices.append(idx)
        assert len(indices) == len(set(indices)) == size
        parts[split] = np.asarray(indices)
    assert not np.intersect1d(parts['dev10k'], parts['holdout']).size
    assert len(source) - len(parts['dev10k']) - len(parts['holdout']) == 1238
    return parts


def apply_gate(gate, training, scores, labels, seed, single_class):
    if gate == FULL:
        meter = Oracle(labels)
        return meter, meter.buy(np.arange(len(labels)), 'review'), False
    meter = training.copy()
    if single_class:
        meter.buy(np.flatnonzero(meter.observed < 0), 'fallback')
        return meter, meter.observed.copy(), False

    automatic_yes = np.zeros(len(labels), dtype=bool)
    if gate.high is not None:
        automatic_yes = scores >= gate.high
    review = (meter.observed < 0) & (scores >= gate.low) & ~automatic_yes
    meter.buy(np.flatnonzero(review), 'routing')
    guess = meter.correct(automatic_yes.astype(np.int8))
    mode = 'lean' if gate.high is None else 'two-sided'
    output, certified, _, _ = audit(meter, guess, seed, mode, TRAINING_BUDGET)
    return meter, output, certified


def evaluate(split, idx, gates, seeds, data, keep_masks, save_runs=True):
    full_x, full_gold, full_labels, full_usage, query, embed_seconds = data
    x = full_x if split == 'full' else full_x[idx]
    gold, labels, usage = full_gold[idx], full_labels[idx], full_usage[idx]
    full_quality = quality(labels, gold)
    full_fee = float(fixed_cost(*usage.sum(axis=0)))
    rows, masks = [], {}
    for seed in seeds:
        start = time.perf_counter()
        training = Oracle(labels)
        _, sample, _, _ = next(discover(x, training, 'nn', seed, query, [TRAINING_BUDGET]))
        single_class = np.unique(training.observed[sample]).size < 2
        scores = fit(x, sample, training.observed[sample])
        training_seconds = time.perf_counter() - start
        for gate in gates:
            start = time.perf_counter()
            meter, output, certified = apply_gate(gate, training, scores, labels, seed, single_class)
            policy_seconds = (training_seconds + time.perf_counter() - start) if gate != FULL else 0.
            paid = meter.phase >= 0
            np.testing.assert_array_equal(output[paid], labels[paid])
            counts = np.bincount(meter.phase[paid], minlength=len(PHASE))
            assert counts.sum() == paid.sum()
            tokens = usage[paid].sum(axis=0)
            fee = float(fixed_cost(*tokens))
            policy_cost = policy_seconds * LOCAL_CNY_PER_SECOND
            embedding_cost = embed_seconds * (len(idx) / len(full_gold)) * LOCAL_CNY_PER_SECOND if gate != FULL else 0.
            cold_cost = fee + policy_cost + embedding_cost
            human = quality(output, gold)
            oracle = quality(output, labels)
            row = dict(split=split, seed=seed, gate=gate.key, family=gate.family, rows=len(idx),
                       human_positives=int(gold.sum()), paid=int(paid.sum()), certified=int(certified),
                       precision=human['precision'], recall=human['recall'], full_precision=full_quality['precision'],
                       full_recall=full_quality['recall'], tp=human['tp'], fp=human['fp'], fn=human['fn'],
                       full_tp=full_quality['tp'], full_fp=full_quality['fp'],
                       lost_full_tp=int(((output == 0) & (labels == 1) & (gold == 1)).sum()),
                       gained_full_tp=int(((output == 1) & (labels == 0) & (gold == 1)).sum()),
                       oracle_precision=oracle['precision'], oracle_recall=oracle['recall'],
                       precision_loss_pp=100 * (full_quality['precision'] - human['precision']),
                       recall_loss_pp=100 * (full_quality['recall'] - human['recall']),
                       full_api_cny=full_fee, api_cny=fee, api_saving=1-fee/full_fee,
                       policy_seconds=policy_seconds, embedding_cny=embedding_cost,
                       warm_cny=fee+policy_cost, cold_cny=cold_cost, cold_saving=1-cold_cost/full_fee,
                       peak_cold_saving=1-(2*fee+policy_cost+embedding_cost)/(2*full_fee))
            row.update({name+'_rows': int(count) for name, count in zip(PHASE, counts)})
            row.update({name: int(value) for name, value in zip(BUCKETS, tokens)})
            rows.append(row)
            if keep_masks:
                masks[f'{gate.key}_{seed}_phase'] = meter.phase
                masks[f'{gate.key}_{seed}_output'] = np.packbits(output)
        print(split, 'finished seed', seed, flush=True)
    if save_runs:
        csvout(DEST / f'{split}-runs.csv', rows)
    if keep_masks:
        tmp = DEST / f'{split}-masks.tmp.npz'
        np.savez_compressed(tmp, indices=idx, **masks)
        tmp.replace(DEST / f'{split}-masks.npz')
    return rows


def summarize(rows):
    means = ('paid', 'training_rows', 'routing_rows', 'audit_rows', 'fallback_rows', 'review_rows',
             'precision', 'recall', 'full_precision', 'full_recall', 'oracle_precision', 'oracle_recall',
             'tp', 'fp', 'full_tp', 'full_fp', 'lost_full_tp', 'gained_full_tp', 'full_api_cny',
             'api_cny', 'warm_cny', 'cold_cny', 'api_saving', 'cold_saving', 'peak_cold_saving')
    groups = {}
    for row in rows:
        groups.setdefault(row['gate'], []).append(row)
    summary = []
    for key, runs in groups.items():
        row = dict(split=runs[0]['split'], gate=key, family=runs[0]['family'], seeds=len(runs), rows=runs[0]['rows'])
        row.update({k: float(np.mean([r[k] for r in runs])) for k in means})
        losses = [max(r['precision_loss_pp'], r['recall_loss_pp']) for r in runs]
        row.update(worst_loss_pp=max(losses), worst_recall_loss_pp=max(r['recall_loss_pp'] for r in runs),
                   worst_precision_loss_pp=max(r['precision_loss_pp'] for r in runs),
                   pass_1pp=sum(v <= 1+1e-10 for v in losses), certified_runs=sum(r['certified'] for r in runs))
        summary.append(row)
    return summary


def freeze_choices(summary):
    choices = {}
    for category, margin in [('primary', 1), ('one-sided', 1), ('two-sided', 1),
                             ('buffered', .5), ('relaxed-2pp', 2), ('relaxed-5pp', 5)]:
        eligible = [r for r in summary if r['worst_loss_pp'] <= margin+1e-10
                    and (category not in ('one-sided', 'two-sided') or r['family'] == category)]
        choices[category] = min(eligible, key=lambda r: (round(r['cold_cny'], 4), r['paid'], r['gate']))['gate'] if eligible else FULL.key
    save(DEST / 'locked-choices.json', dict(choices=choices, development_sha256=digest(DEST/'dev10k-runs.csv'),
                                            development_seeds=list(SEEDS), confirmation_seeds=list(CONFIRM_SEEDS)))
    return choices


def verify_original(rows):
    from prepare import OUT
    for r in rows:
        if r['gate'] != ORIGINAL.key:
            continue
        with (OUT/'replays-v2'/f"new_toxic-deepseek-{r['seed']}.csv").open() as stream:
            prior = next(s for s in csv.DictReader(stream) if s['method'] == 'S6-lean')
        for k in ('tp', 'fp', 'fn'):
            assert r[k] == int(prior['final_'+k])
        for k in PHASE:
            assert r[k+'_rows'] == int(prior[k+'_labels'])
        assert abs(r['api_cny'] - float(prior['standard_api_cny'])) < 1e-10


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('develop', 'confirm', 'time-development'))
    args = parser.parse_args()
    DEST.mkdir(exist_ok=True)
    parts = split_indices()
    x, gold, labels, receipt_fees, query, embed_seconds = gettable('new/toxic', 'deepseek')
    usage = load_usage('new/toxic', receipt_fees)
    data = (x, gold, labels, usage, query, embed_seconds)
    if args.stage == 'develop':
        if (DEST/'locked-choices.json').exists():
            raise SystemExit('Development is locked. Use confirm to evaluate the saved choices.')
        runs = evaluate('dev10k', parts['dev10k'], GRID, SEEDS, data, False)
        summary = summarize(runs)
        csvout(DEST/'dev10k-summary.csv', summary)
        print(freeze_choices(summary), flush=True)
        return
    lock = json.loads((DEST/'locked-choices.json').read_text())
    assert lock['development_sha256'] == digest(DEST/'dev10k-runs.csv')
    if args.stage == 'time-development':
        start = time.perf_counter()
        runs = evaluate('dev10k', parts['dev10k'], GRID, SEEDS, data, False, save_runs=False)
        summarize(runs)
        elapsed = time.perf_counter() - start
        with (DEST/'dev10k-runs.csv').open() as stream:
            saved = list(csv.DictReader(stream))
        assert len(runs) == len(saved)
        for old, new in zip(saved, runs):
            assert all(str(new[k]) == old[k] for k in ('gate','seed','tp','fp','paid','routing_rows','audit_rows'))
        embedding = embed_seconds * len(parts['dev10k'])/len(gold) * LOCAL_CNY_PER_SECOND
        dev_api = runs[0]['full_api_cny']
        save(DEST/'development-cost.json', dict(full_dev_api_cny=dev_api, embedding_cny=embedding,
              grid_compute_seconds=elapsed, grid_compute_cny=elapsed*LOCAL_CNY_PER_SECOND,
              setup_cny=dev_api+embedding+elapsed*LOCAL_CNY_PER_SECOND,
              human_label_cost='Existing dataset labels; incremental acquisition cost unmeasured.',
              accounting='One full development scan, one cold embedding, single-thread replay and aggregation of all candidates.'))
        return
    gates = [BY_KEY[key] for key in dict.fromkeys([FULL.key, ORIGINAL.key, *lock['choices'].values()])]
    for split, seeds in [('holdout', CONFIRM_SEEDS), ('full', SEEDS)]:
        runs = evaluate(split, parts[split], gates, seeds, data, True)
        if split == 'full':
            verify_original(runs)
        csvout(DEST/f'{split}-summary.csv', summarize(runs))


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
