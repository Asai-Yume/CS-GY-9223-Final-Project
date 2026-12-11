"""Extract paper-level aggregates from the project's frozen experiment directory."""

import argparse
from math import floor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
TABLES = ROOT / "tables"
SEEDS = [11, 23, 37, 53]
TASKS = {"film": "Film", "organism": "Organism", "threat": "Threat", "toxic": "Toxic"}
METHODS = {"S1": "Full scan", "TAR-heuristic": "Heuristic TAR",
           "TAR-target": "Target TAR", "S6-lean": "NN + audit"}


def tex_rows(name, rows):
    content = "".join(" & ".join(row) + r" \\" + "\n" for row in rows)
    (TABLES / name).write_text(content, encoding="utf-8")


def save_data(name, frame):
    frame.to_csv(DATA / name, index=False, float_format="%.9g")


def controlled(study):
    curves = pd.read_csv(study / "H2-official-test.csv")
    save_data("acquisition.csv", curves[(curves.budget == 1000)
              & curves.method.isin(["Random", "Discovery"])])
    keys = ["group", "prevalence", "table_seed", "run_seed", "method"]
    raw = pd.concat([pd.read_csv(p, usecols=keys + ["budget", "recall"])
                     for p in sorted((study / "official-test-grid").glob("*.csv"))])
    raw = raw[raw.method.isin(["Discovery", "Random"])]
    groups = raw.groupby(keys).size().index
    first = raw[raw.recall >= .90].groupby(keys).budget.min().reindex(groups)
    reached = first.groupby(["prevalence", "method"]).agg(["size", "count", "median"])
    save_data("heldout-attainment.csv", reached.reset_index().rename(columns={
        "size": "trajectories", "count": "reached", "median": "median_first_budget_if_reached"}))

    keys = ["group", "prevalence", "method", "budget"]
    cols = keys + ["table_seed", "seed", "subtypes", "raw_recall", "labels",
                   "final_precision", "final_recall"]
    runs = pd.concat([pd.read_csv(p, usecols=cols)
                      for p in sorted((study / "controlled-grid").glob("*.csv"))])
    random_runs = runs[runs.method == "S2"]
    y = random_runs.raw_recall.to_numpy() >= .9
    groups = random_runs.group.to_numpy()
    expected = random_runs.budget * random_runs.prevalence
    published = pd.read_csv(study / "H1-held-out.csv").set_index("predictor")
    scores = {}
    for name, feature in [("Training budget", np.log10(random_runs.budget)),
                          ("Expected positives", np.log1p(expected)),
                          ("Expected positives per subtype", np.log1p(expected / random_runs.subtypes))]:
        X = feature.to_numpy().reshape(-1, 1)
        prob = np.zeros(len(y))
        for train, test in LeaveOneGroupOut().split(X, groups=groups):
            model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
            model.fit(X[train], y[train])
            prob[test] = model.predict_proba(X[test])[:, 1]
        scores[name] = (roc_auc_score(y, prob), brier_score_loss(y, prob))
    for key, name in [("prevalence", "Prevalence"), ("sample-only", "Observed positives + neighbor purity"),
                      ("controlled subtype count", "Observed positives per subtype + neighbor purity")]:
        row = published.loc[key]
        scores[name] = (row.auc_success, row.brier)
    ordered = ["Training budget", "Prevalence", "Expected positives", "Expected positives per subtype",
               "Observed positives + neighbor purity", "Observed positives per subtype + neighbor purity"]
    save_data("h1-predictors.csv", pd.DataFrame([(s, *scores[s]) for s in ordered],
              columns=["predictor", "auc", "brier"]))
    tex_rows("h1.tex", [(s, f"{scores[s][0]:.3f}", f"{scores[s][1]:.3f}") for s in ordered])
    runs = runs[runs.seed.isin(SEEDS)].copy()
    assert not runs.duplicated(keys + ["table_seed", "seed"]).any()
    runs["ok"] = (runs.final_precision >= .9) & (runs.final_recall >= .9)
    scored = runs.groupby(keys).agg(passes=("ok", "all"), n=("ok", "size"),
                                    mean_labels=("labels", "mean")).reset_index()
    assert scored.n.eq(20).all() and len(scored) == 7 * 8 * 4 * 3
    cells = []
    for (group, rate), options in scored.groupby(["group", "prevalence"]):
        eligible = options[options.passes & (options.mean_labels < 10_000)]
        if eligible.empty:
            method, budget, labels = "Full", 0, 10_000
        else:
            best = eligible.sort_values(["mean_labels", "budget", "method"]).iloc[0]
            method, budget, labels = best.method, best.budget, best.mean_labels
        cells.append((group, rate, method, budget, labels, 1 - labels / 10_000))
    save_data("subtype-map.csv", pd.DataFrame(cells, columns=[
        "predicate", "prevalence", "method", "budget", "mean_labels", "saving"]))
    save_data("audit-floor.csv", pd.read_csv(study / "finite-audit-floor.csv"))


def audit_table(study):
    n, prevalence = 500_000, .001
    scale = pd.read_csv(study / "H3-scale.csv").set_index(["n", "prevalence", "method", "budget"])
    discovery = scale.loc[(n, prevalence, "S4", 1000)]
    routing = pd.read_csv(study / "H3-routing-tar.csv").set_index(["n", "prevalence", "method"])
    methods = [("Full scan", routing.loc[(n, prevalence, "S1")]),
               ("Audited query-score discovery", discovery),
               ("NN + lean audit", routing.loc[(n, prevalence, "S6-lean")]),
               ("Heuristic TAR", routing.loc[(n, prevalence, "TAR-heuristic")]),
               ("Target TAR", routing.loc[(n, prevalence, "TAR-target")])]
    rows = []
    for name, run in methods:
        percent = 100 * run.labels / n
        digits = 2 if percent < 1 else 1
        rows.append([name, f"{floor(run.labels + .5):,}", f"{percent:.{digits}f}\\%",
                     f"{100 * run.final_recall:.1f}\\%"])
    tex_rows("audit.tex", rows)


def paid(study, artifacts):
    fronts = pd.read_csv(study / "same-quality-frontier.csv")
    chosen = fronts[(fronts.oracle == "deepseek") & (fronts.tolerance_pp == 1)
                    & (fronts.price_schedule == "fixed_off_peak")
                    & (fronts.cny_per_hour == 5) & fronts.cold]
    reweighted = chosen[chosen.setting.str.startswith("controlled/")].copy()
    parts = reweighted.setting.str.split("/", expand=True)
    reweighted["task"], reweighted["prevalence"] = parts[1], parts[2].astype(float)
    save_data("payoff-map.csv", reweighted[["task", "prevalence", "method", "budget",
              "runs", "total_cny", "full_cny", "saving", "precision", "recall"]])
    labels = pd.read_csv(study / "fullscan-human-quality.csv").set_index("task")
    prices = chosen.set_index("setting")
    rows = []
    for task, display in TASKS.items():
        full, best = labels.loc[task], prices.loc["new/" + task]
        rows.append([display, f"{full.n:,.0f}", f"{full.gold_positive:,.0f}",
                     f"{full.precision*100:.1f}/{full.recall*100:.1f}", f"{best.full_cny:.2f}",
                     METHODS[best.method], f"{100*best.precision:.1f}/{100*best.recall:.1f}",
                     f"{best.total_cny:.2f}", f"{best.saving*100:.1f}"])
    tex_rows("natural.tex", rows)
    runs = pd.read_csv(study / "method-comparison.csv")
    runs = runs[(runs.setting == "new/film") & (runs.oracle == "deepseek")
                & (runs.budget == 1000)].set_index("method")
    rows = []
    for method, display in [("S6-random-lean", "Uniform"), ("S6-lean", "Nearest neighbor")]:
        r = runs.loc[method]
        cost = r.standard_api_cny + (r.local_policy_seconds + r.cold_embedding_seconds)*5/3600
        rows.append([display, f"{r.training_labels:,.0f}", f"{r.routing_labels:,.0f}",
                     f"{r.audit_labels:,.0f}", f"{r.labels:,.0f}", f"{r.standard_api_cny:.2f}",
                     f"{cost:.2f}", f"{100*r.final_precision:.1f}/{100*r.final_recall:.1f}"])
    tex_rows("film-stages.tex", rows)
    diagnostic = pd.read_csv(artifacts / "lr-stage-diagnostics-v1" / "summary.csv")
    diagnostic = diagnostic[(diagnostic.study == "dense_grid") & (diagnostic.n == 50_000)
                            & (diagnostic.method == "nearest_neighbor")].sort_values("training_budget")
    cols = ["training_budget", "fitted_models", "mean_heldout_lr_precision",
            "mean_heldout_lr_recall", "mean_final_all_precision", "mean_final_all_recall",
            "mean_api_cost_cny", "full_scan_api_cost_cny"]
    save_data("film-budget.csv", diagnostic[diagnostic.setting == "p1pct-50k"][cols])
    assert len(diagnostic) == 19 * 5
    save_data("film-budget-grid.csv", diagnostic[["training_budget", "prevalence", "model_attempts",
              "n_heldout_lr_f1", "mean_heldout_lr_f1", "mean_api_savings_fraction"]])
    curation = pd.read_csv(artifacts / "dbpedia-film-10k-p001-v1" /
                           "curation-study-2026-12-08" / "detailed-summary.csv")
    names = {"random": "Uniform", "nearest_neighbor": "Nearest neighbor",
             "cluster_bandit": "Cluster bandit", "query_guided": "Query-guided descriptions",
             "ai_curated_then_random": "Simulated curator + uniform",
             "ai_curated_then_nn": "Simulated curator + NN"}
    rows = []
    for r in curation[curation.training_budget == 1000].itertuples():
        low, high = r.training_positives_min, r.training_positives_max
        count = f"{low}" if low == high else f"{low}--{high}"
        rows.append([names[r.method], count, f"{r.test_precision_mean*100:.1f}\\%",
                     f"{r.test_recall_mean*100:.1f}\\%"])
    tex_rows("curation.tex", rows)
    toxic = pd.read_csv(artifacts / "toxic-routing-j5-v1" / "holdout-summary.csv")
    save_data("toxic-holdout.csv", toxic[["gate", "family", "seeds", "rows", "paid", "precision",
              "recall", "api_cny", "cold_cny", "pass_1pp", "cold_saving"]])
    toxic = toxic.set_index("gate")
    policies = [("full", "Full scan"), ("low-0.030", "One-sided (0.030)"),
                ("low-0.065", "One-sided (0.065)"), ("low-0.095-high-0.75", "Two-sided (0.095, 0.750)")]
    rows = []
    for gate, name in policies:
        r = toxic.loc[gate]
        rows.append([name, f"{floor(r.paid + .5):,}", f"{100*r.precision:.2f}\\%",
                     f"{100*r.recall:.2f}\\%", f"{r.cold_cny:.2f}", f"{r.pass_1pp}/{r.seeds}"])
    tex_rows("toxic.tex", rows)


def jev_table(reports):
    predicate = "toxic.toxic"
    jev = pd.read_csv(reports / "j2_s5_natural.csv").set_index("predicate_id").loc[predicate]
    full = pd.read_csv(reports / "j6_label_quality.csv").set_index("predicate_id").loc[predicate]
    cells = pd.read_csv(reports / "j6_replay_cells.csv")
    natural = cells[(cells["filter"] == predicate) & (cells.N == full.rows)
                    & (cells.p == jev.positives / jev.N)]
    cascade, = natural[natural.method == "S5b"].itertuples(index=False)
    # A replay that buys every DeepSeek row carries the full-scan API cost.
    full_costs = natural[(natural.ds_calls_mean == full.rows) & (natural.jev_calls_mean == 0)]
    full_cost, = full_costs[["ds_usd_offpeak", "ds_usd_peak"]].drop_duplicates().itertuples(index=False)
    assert full.rows == jev.N == cascade.jev_calls_mean and cascade.ds_calls_mean == jev.jev_yeses
    policies = [("Full DeepSeek", full.rows, full.precision, full.tpr,
                 full_cost.ds_usd_offpeak, full_cost.ds_usd_peak),
                ("Full Jev", 0, jev.precision, jev.tpr, cascade.jev_usd, cascade.jev_usd),
                ("Jev then DeepSeek", cascade.ds_calls_mean, cascade.precision_gold, cascade.recall_gold,
                 cascade.jev_usd + cascade.ds_usd_offpeak, cascade.jev_usd + cascade.ds_usd_peak)]
    tex_rows("jev.tex", [(name, f"{calls:,.0f}", f"{100*precision:.1f}\\%", f"{100*recall:.1f}\\%",
                          f"{offpeak:.4f}", f"{peak:.4f}") for name, calls, precision, recall, offpeak, peak in policies])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifacts", type=Path, help="Directory containing workplan-no-jev-v1/")
    parser.add_argument("--kai-reports", type=Path, help="Released kai/reports/ directory for the independent Jev table")
    args = parser.parse_args()
    study = args.artifacts / "workplan-no-jev-v1"
    DATA.mkdir(exist_ok=True)
    TABLES.mkdir(exist_ok=True)
    controlled(study)
    audit_table(study)
    paid(study, args.artifacts)
    if args.kai_reports is not None:
        jev_table(args.kai_reports)


if __name__ == "__main__":
    main()
