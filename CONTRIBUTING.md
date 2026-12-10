# Contributing

`main` holds reviewed work. Each person works on a branch per stage:

- Kai: `kai/j7`, `kai/j8`, …
- Boqing: `boqing/b1`, `boqing/b2`, …

Pull `main` before starting a stage, do the work on your branch, write `reports/<stage>.md`, push the branch, and open a pull request. Merge only after the other person has read the report and the tests pass. Do not force-push `main`; force-pushing a personal branch is allowed only before review.

## Append-only records

`LOG.md`, `DECISIONS.md` and `reports/cost_ledger.csv` are append-only: add new lines, never edit or reorder old ones. `.gitattributes` uses `merge=union` for these files so additions from two branches merge without conflicts.

- Kai's decisions continue in the **D-0xx** range (next free number).
- Boqing's decisions start at **D-200** (D-200, D-201, …). Do not reuse a number.
- `reports/cost_ledger.csv` holds **detail rows only**; the totals are regenerated into the ignored `reports/cost_ledger_summary.csv`. Every paid call gets a detail row with `who = kai` or `who = boqing`.

## Paid calls

Before any paid job:

1. Print a dry-run estimate: rows × tokens × current price.
2. Get the team's explicit OK. The per-job approval threshold is $10; the project cap is recorded in `DECISIONS.md`.
3. Run only the cache filler, never a live call inside an experiment.
4. Append a ledger row with stage, who, dataset, filter, purpose, calls, input/output tokens and dollars.
5. Update the running total in `LOG.md`.

Never re-query a cached key. Never put gold labels into a strategy.

## Keys

Keys live only in each person's own `.env`, which is ignored. Never commit, paste into a report, print in a terminal transcript or share a key. If a key leaks, revoke it at once and record only the revocation in `LOG.md` (never the value).

## Results and artifacts

Result tables, figures, caches, models and logs never go in git. When the other person needs one, put it in the shared folder and add a row to `ARTIFACTS.md` with path, bytes, SHA-256, rows, stage and the archive that holds it. Update `ARTIFACTS.md` with the archive size and SHA-256 when the archive changes.

## Before a pull request

```bash
python -m pytest -q
python scripts/verify_artifacts.py   # if the stage used shared artifacts
git status --short                   # only source, docs, reports/*.md, ledger
```

The PR template asks for the stage, what changed, tests run, spend and decisions added.
