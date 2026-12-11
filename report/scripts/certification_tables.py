"""Rebuild the two certification-study tables from the published stage summaries."""
import argparse
import csv
from pathlib import Path

from prepare_results import tex_rows


def records(path):
    with path.open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))

def percent(value):
    return f"{float(value) * 100:.1f}".removesuffix('.0') + r'\%'


def decision_table(directory):
    data = records(directory / 'j4_decision_accuracy_method.csv')
    body = []
    for method, param, budgets in [('S2', 'n', (200, 1000)), ('S3', 'budget', (2000, 20000, 50000)),
                                   ('S4', 'budget', (2000, 20000, 50000))]:
        for value in budgets:
            selected = [r for r in data if r['strategy'] == method and float(r[param]) == value
                        and (method != 'S3' or float(r['n']) == 1000)
                        and (method != 'S4' or float(r['checkpoint']) == 1000)]
            row, = selected
            if method == 'S2':
                number = f'{value:,}'.replace(',', '{,}')
                policy = fr"U, $n={number}$"
                accepted = int(row['accepted_runs']) / int(row['proxy_runs'])
            else:
                prefix = 'U+C' if method == 'S3' else 'D+C'
                policy = fr"{prefix}, $B_a={value // 1000}$k"
                accepted = float(row['accept_rate'])
            body.append([policy, percent(accepted), percent(row['accept_precision']),
                         percent(row['false_accept_rate']), percent(row['false_reject_rate'])])
    tex_rows('decision-accuracy.tex', body)


def oracle_table(directory, stage_report):
    deepseek = {r['predicate_id']: r for r in records(directory / 'j6_label_quality.csv')}
    jev = {r['predicate_id']: r for r in records(directory / 'j2_s5_natural.csv')}
    ratios = {}
    for line in stage_report.read_text().splitlines():
        cells = [v.strip() for v in line.strip('|').split('|')]
        if len(cells) == 9 and cells[1:3] == ['0.1%', 'S3']:
            predicate = cells[0].split('/')[-1]
            ratios[predicate] = [float(v) for v in cells[3:5]]
    body = []
    for name in ('dbpedia.film', 'dbpedia.organism', 'jigsaw.threat', 'toxic.toxic'):
        precision = [100 * float(model[name]['precision']) for model in (deepseek, jev)]
        rho = ratios[name]
        # At p = 1/1000, rho = (FPR / TPR) * 999.
        crossover = [100 * r / (999 + r) for r in rho]
        body.append([name.split('.')[-1].title(), *(f'{x:.1f}' for x in precision),
                     *(f'{x:.1f}' for x in rho), *(f'{x:.2f}' for x in crossover)])
    tex_rows('labeler-quality.tex', body)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('kai_reports', type=Path)
    parser.add_argument('j7_report', type=Path)
    args = parser.parse_args()
    decision_table(args.kai_reports)
    oracle_table(args.kai_reports, args.j7_report)
