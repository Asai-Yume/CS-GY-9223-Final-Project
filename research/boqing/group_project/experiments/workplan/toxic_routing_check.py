"""Check the frozen Toxic runs against row-level masks, reference labels and API receipts."""
import csv
import json
from math import ceil

import numpy as np

from ledger import csvout
from policies import PHASE
from prepare import digest, save
from replay import gettable, SEEDS
from token_costs import BUCKETS, load_usage
from toxic_routing import BY_KEY, CONFIRM_SEEDS, DEST, FULL, GRID, ORIGINAL, split_indices


def csv_rows(name):
    with (DEST/name).open(newline='') as stream:
        return list(csv.DictReader(stream))


def paired_interval(gold, baseline, outputs):
    """Resample comments jointly across the full scan and all fixed policy fits."""
    num_seeds = len(outputs)
    codes = 2*gold.astype(int) + baseline
    for prediction in outputs:
        codes = 2*codes + prediction
    values, counts = np.unique(codes, return_counts=True)
    truth = values >> (num_seeds + 1)
    deepseek = (values >> num_seeds) & 1
    predicted = (values[:, None] >> np.arange(num_seeds-1, -1, -1)) & 1
    weights = np.random.default_rng(221).multinomial(len(gold), counts/len(gold), size=2000)
    positives = weights @ truth
    full_tp = weights @ (truth*deepseek)
    policy_tp = weights @ (predicted*truth[:, None])
    p_diff = (policy_tp / (weights @ predicted)).mean(axis=1) - full_tp/(weights @ deepseek)
    r_diff = (policy_tp / positives[:, None]).mean(axis=1) - full_tp/positives
    return {metric+'_'+end+'_pp': float(v) for metric, samples in [('precision', p_diff), ('recall', r_diff)]
            for end, v in zip(('lo', 'hi'), np.quantile(100*samples, [.025, .975]))}


def plot_confirmation(choices, intervals):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MultipleLocator

    results = {r['gate']: r for r in csv_rows('holdout-summary.csv')}
    bounds = {r['gate']: r for r in intervals}
    names = {FULL.key: 'Full DeepSeek', ORIGINAL.key: 'Original one-sided',
             choices['one-sided']: 'Tuned one-sided', choices['primary']: 'Selected two-sided'}
    keys = list(names)
    y = np.arange(len(keys))[::-1]
    fig, (calls, quality) = plt.subplots(1, 2, figsize=(10.4, 3.65), sharey=True,
                                        gridspec_kw={'width_ratios': [1.3, 1]})
    fig.subplots_adjust(left=.15, right=.98, bottom=.25, top=.86, wspace=.16)
    offset = np.zeros(len(keys))
    for name, phases, color in [('Training', ['training_rows'], '#d69f5b'),
                                ('Review', ['routing_rows', 'review_rows'], '#427298'),
                                ('Audit', ['audit_rows', 'fallback_rows'], '#73a79b')]:
        values = np.array([sum(float(results[key][p]) for p in phases)/1000 for key in keys])
        calls.barh(y, values, left=offset, height=.43, color=color, label=name)
        offset += values
    for level, total in zip(y, offset):
        calls.text(total+.35, level, f'{total:.1f}k', va='center', fontsize=8)
    calls.set_yticks(y, names.values())
    calls.set_xlim(0, 44)
    calls.set_xlabel('Comments sent to DeepSeek (thousands)')
    calls.set_title('Where the calls went', loc='left')
    calls.legend(loc='upper left', bbox_to_anchor=(0, -.25), ncol=3, frameon=False, fontsize=8)
    for metric, shift, color, marker in [('precision', .11, '#9b5428', 'o'), ('recall', -.11, '#267a72', 's')]:
        for index, (key, level) in enumerate(zip(keys, y)):
            r, b = results[key], bounds[key]
            value = 100*(float(r[metric]) - float(r['full_'+metric]))
            low, high = b[metric+'_lo_pp'], b[metric+'_hi_pp']
            quality.errorbar(value, level+shift, xerr=[[max(0,value-low)], [max(0,high-value)]],
                             fmt=marker, ms=4, capsize=3, color=color,
                             label=metric.title() if index == 0 else None)
    quality.axvline(-1, color='#914c42', ls='--', lw=1, label='−1 pp limit')
    quality.axvline(0, color='#7c8991', lw=.8, zorder=0)
    quality.set_xlim(-2.15, 2.05)
    quality.xaxis.set_major_locator(MultipleLocator(1))
    quality.set_xlabel('Difference from Full scan (percentage points)')
    quality.set_title('Quality against human labels', loc='left')
    quality.legend(loc='upper left', bbox_to_anchor=(0, -.25), ncol=3, frameon=False, fontsize=8)
    for ax in (calls, quality):
        ax.spines[['top','right','left']].set_visible(False)
        ax.tick_params(axis='y', length=0)
        ax.grid(axis='x', color='#e4e8e9', lw=.7)
        ax.set_axisbelow(True)
    for extension in ('png', 'pdf'):
        fig.savefig(DEST/f'holdout-routing.{extension}', dpi=170, bbox_inches='tight')
    plt.close(fig)


def one_query_cost(parts, gold, deepseek, tokens, selected):
    setup = json.loads((DEST/'development-cost.json').read_text())
    holdout = parts['holdout']
    outside = np.ones(len(gold), dtype=bool)
    outside[holdout] = False
    pilot = outside.copy()
    pilot[parts['dev10k']] = False
    assert int(pilot.sum()) == 1238
    tariff = np.array([.02, 1., 4.]) / 1e6
    dev_fee = tokens[parts['dev10k']].sum(axis=0) @ tariff
    pilot_fee = tokens[pilot].sum(axis=0) @ tariff
    full_fee = tokens.sum(axis=0) @ tariff
    assert abs(dev_fee - setup['full_dev_api_cny']) < 1e-10
    full_tp = int(gold @ deepseek.astype(np.int64))
    full_p = full_tp / deepseek.sum()
    full_r = full_tp / gold.sum()
    outside_tp = int(gold[outside] @ deepseek[outside].astype(np.int64))
    runs = [r for r in csv_rows('holdout-runs.csv') if r['gate'] == selected]
    scenarios = []
    for r in runs:
        tp = outside_tp + int(r['tp'])
        positives = int(deepseek[outside].sum()) + int(r['tp']) + int(r['fp'])
        cost = setup['setup_cny'] + pilot_fee + float(r['cold_cny'])
        scenarios.append(dict(seed=int(r['seed']), rows=len(gold), gate=selected,
                              development_setup_cny=setup['setup_cny'], pilot_full_cny=pilot_fee,
                              holdout_cold_cny=float(r['cold_cny']), cold_cny=cost, full_scan_cny=full_fee,
                              saving=1-cost/full_fee, precision=tp/positives, recall=tp/gold.sum(),
                              within_1pp=bool(full_p-tp/positives <= .01 and full_r-tp/gold.sum() <= .01)))
    csvout(DEST/'one-query-cost.csv', scenarios)
    batch_full = float(runs[0]['full_api_cny'])
    batch_cold = float(np.mean([float(r['cold_cny']) for r in runs]))
    per_batch_gain = batch_full-batch_cold
    save(DEST/'cost-scenarios.json', dict(development_setup_cny=setup['setup_cny'],
         unique_rows_one_query=len(gold), one_query_full_cny=float(full_fee),
         one_query_cold_cny=float(np.mean([r['cold_cny'] for r in scenarios])),
         one_query_saving=float(np.mean([r['saving'] for r in scenarios])),
         one_query_passes=sum(r['within_1pp'] for r in scenarios),
         separate_batch_full_cny=batch_full, separate_batch_execution_cny=batch_cold,
         separate_first_batch_with_setup_cny=batch_cold+setup['setup_cny'],
         separate_batches_to_break_even=ceil(setup['setup_cny']/per_batch_gain) if per_batch_gain>0 else None))


def main():
    parts = split_indices()
    lock = json.loads((DEST/'locked-choices.json').read_text())
    assert lock['development_sha256'] == digest(DEST/'dev10k-runs.csv')
    development = csv_rows('dev10k-runs.csv')
    expected_dev = {(gate.key, seed) for gate in GRID for seed in SEEDS}
    assert len(development) == len(expected_dev) and {(r['gate'], int(r['seed'])) for r in development} == expected_dev
    gates = {FULL.key, ORIGINAL.key, *lock['choices'].values()}
    _, reference, deepseek, receipt_fees, _, _ = gettable('new/toxic', 'deepseek')
    usage = load_usage('new/toxic', receipt_fees)
    checks, intervals = {}, []
    for split, seeds in [('holdout', CONFIRM_SEEDS), ('full', SEEDS)]:
        idx = parts[split]
        gold, baseline, tokens = reference[idx], deepseek[idx], usage[idx]
        rows = csv_rows(split+'-runs.csv')
        expected = {(gate, seed) for gate in gates for seed in seeds}
        assert len(rows) == len(expected) and {(r['gate'], int(r['seed'])) for r in rows} == expected
        with np.load(DEST/(split+'-masks.npz')) as archive:
            np.testing.assert_array_equal(archive['indices'], idx)
            for gate in sorted(gates):
                predictions = []
                for row in (r for r in rows if r['gate'] == gate):
                    key = gate+'_'+row['seed']
                    prediction = np.unpackbits(archive[key+'_output'], count=len(idx))
                    phase = archive[key+'_phase']
                    assert phase.shape == idx.shape and np.isin(phase, range(-1, len(PHASE))).all()
                    paid = phase >= 0
                    assert int(paid.sum()) == int(row['paid'])
                    np.testing.assert_array_equal(prediction[paid], baseline[paid])
                    if BY_KEY[gate].high is None:
                        assert not prediction[~paid].any()
                    for i, name in enumerate(PHASE):
                        assert int((phase == i).sum()) == int(row[name+'_rows'])
                    tp = int(gold @ prediction.astype(np.int64))
                    assert tp == int(row['tp']) and int(prediction.sum())-tp == int(row['fp'])
                    assert int(gold.sum())-tp == int(row['fn'])
                    assert abs(tp/prediction.sum() - float(row['precision'])) < 1e-12
                    assert abs(tp/gold.sum() - float(row['recall'])) < 1e-12
                    counts = tokens[paid].sum(axis=0)
                    assert all(int(row[k]) == t for k,t in zip(BUCKETS, counts))
                    fee = (counts[0]*.02 + counts[1] + counts[2]*4)/1e6
                    assert abs(fee-float(row['api_cny'])) < 1e-10
                    assert abs(fee+float(row['embedding_cny'])+5*float(row['policy_seconds'])/3600-float(row['cold_cny'])) < 1e-10
                    predictions.append(prediction)
                if split == 'holdout':
                    intervals.append(dict(split=split, gate=gate, **paired_interval(gold, baseline, predictions)))
        checks[split] = len(rows)
    csvout(DEST/'holdout-paired-intervals.csv', intervals)
    one_query_cost(parts, reference, deepseek, usage, lock['choices']['primary'])
    plot_confirmation(lock['choices'], intervals)
    save(DEST/'verification.json', dict(development_runs=len(development), checked_row_masks=checks,
                                       lock_sha256=digest(DEST/'locked-choices.json'), original_matched_seeds=len(SEEDS),
                                       distinct_dev_holdout_content=True, row_costs_match_receipts=True,
                                       historical_comparison='new/toxic S6-lean', new_api_calls=0))
    print('Verified', checks, 'locked replays and', len(development), 'development runs.')


if __name__ == '__main__':
    main()
