"""Check the paired replay ledger and rebuild the size table using only released counts."""
import csv
from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parents[1]


def main():
    with (ROOT / 'data/film-size-runs.csv').open() as handle:
        rows = list(csv.DictReader(handle))
    table_seeds = {101, 211, 307, 409, 503}
    sampler_seeds = {11, 23, 37, 53, 71}
    sizes = (10_000, 50_000, 100_000)
    assert len(rows) == len(sizes) * len(table_seeds) * len(sampler_seeds)
    summaries, body = [], []
    for size in sizes:
        group = [r for r in rows if int(r['n']) == size]
        assert {(int(r['table_seed']), int(r['seed'])) for r in group} == {
            (table, seed) for table in table_seeds for seed in sampler_seeds}
        assert len({r['index_sha256'] for r in group}) == 5
        cheaper = passes = joint = census = 0
        for row in group:
            assert int(row['gold_positives']) == size // 1000
            assert int(row['training_labels']) == int(row['training_budget']) == 1000
            phases = ('training', 'routing', 'audit', 'fallback')
            assert sum(int(row[p + '_labels']) for p in phases) == int(row['labels']) <= size
            assert abs(sum(float(row[p + '_api_cny']) for p in phases) - float(row['proxy_api_cny'])) < 1e-9
            for arm in ('full_', 'proxy_'):
                tp, fp, fn, tn = (int(row[arm + k]) for k in ('tp', 'fp', 'fn', 'tn'))
                assert tp + fp + fn + tn == size and tp + fn == size // 1000
                assert abs(float(row[arm + 'precision']) - tp / max(tp + fp, 1)) < 1e-10
                assert abs(float(row[arm + 'recall']) - tp / (tp + fn)) < 1e-10
                hit, miss, out = (int(row[arm + k]) for k in (
                    'input_cache_hit_tokens', 'input_cache_miss_tokens', 'output_tokens'))
                api = (.02 * hit + miss + 4 * out) / 1_000_000
                assert abs(api - float(row[arm + 'api_cny'])) < 1e-9
                local = (5 / 3600 * (float(row['local_policy_seconds']) +
                                      float(row['cold_embedding_seconds']))) if arm == 'proxy_' else 0
                assert abs(api + local - float(row[arm + 'total_cny'])) < 1e-9
            eligible = all(float(row['proxy_' + m]) + .01 + 1e-12 >= float(row['full_' + m])
                           for m in ('precision', 'recall'))
            assert (row['within_one_pp'] == 'True') == eligible
            costs_less = float(row['proxy_total_cny']) < float(row['full_total_cny'])
            passes += eligible
            cheaper += costs_less
            joint += eligible and costs_less
            census += int(row['labels']) == size
        values = {key: mean(float(r[key]) for r in group) for key in (
            'labels', 'training_labels', 'routing_labels', 'audit_labels', 'fallback_labels',
            'proxy_api_cny', 'local_cny', 'proxy_total_cny', 'full_total_cny',
            'proxy_precision', 'proxy_recall', 'full_precision', 'full_recall')}
        savings = 100 * (1 - values['proxy_total_cny'] / values['full_total_cny'])
        summaries.append(dict(n=size, matches=size//1000, pairs=len(group), **values,
                              saving_pct=savings, census_pairs=census, within_one_pp=passes,
                              cheaper_pairs=cheaper, cheaper_and_within_one_pp=joint))
        body.append(' & '.join([f'{size:,}', f"{values['labels']:,.0f}",
                                f"{values['full_total_cny']:.2f}", f"{values['proxy_total_cny']:.2f}",
                                f'{savings:.1f}\\%', f'{joint}/{len(group)}']) + r' \\')
    with (ROOT / 'data/film-size-summary.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=summaries[0])
        writer.writeheader()
        writer.writerows(summaries)
    (ROOT / 'tables/film-size.tex').write_text('\n'.join(body) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
