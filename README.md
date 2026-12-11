# needle — when do proxy models pay off for rare semantic filters?

This is the CS-GY 9223 final project of Kai Kang and Boqing Xin: a cost-and-quality study of proxy models and LLM/Jev oracles for rare semantic filters. It compares random-sample proxies, active discovery, certification, verification and fallbacks against calling an LLM or Jev on every row.

[Read the merged report](report/project-6-report.pdf) · [Reproduce its figures and tables](report/REPRODUCE.md) · [Fixed-prevalence film size experiment](report/data/film-size-summary.csv)

## Setup

Use Python 3.13 and [uv](https://docs.astral.sh/uv/). The commands are the same on Windows PowerShell, macOS and Linux; only the activation path differs.

```bash
uv venv .venv --python 3.13
# CPU-only PyTorch:
uv pip install -r requirements.txt
```

For the CUDA 13.0 build used for the embeddings (Linux or Windows with an NVIDIA GPU):

```bash
uv pip install \
  --index-url https://pypi.org/simple \
  --extra-index-url https://download.pytorch.org/whl/cu130 \
  --index-strategy unsafe-best-match \
  -r requirements.txt
```

Activate with `.venv\Scripts\activate` on Windows or `source .venv/bin/activate` on macOS/Linux. Copy `.env.example` to `.env` and fill only your own keys; `.env` is ignored and must never be printed or committed.

## Shared artifacts

Large inputs and outputs are not in git. Kai places five archives in the shared NYU Google Drive folder; each archive is also listed with its SHA-256 in `ARTIFACTS.md`.

| archive | unpack into | contents |
|---|---|---|
| `labels.zip` | `cache/labels/` | Jev and DeepSeek label caches, including the full-pass and prompt-B caches |
| `embeddings.zip` | `cache/embeddings/` | pool embeddings, row-id indexes and filter-text vectors |
| `processed-data.zip` | `data/processed/` | normalized `toxic`, `jigsaw`, `dbpedia` and `dbpedia_all` parquet files |
| `results.zip` | `reports/` | ignored result CSV/JSON/parquet tables and stage statistics |
| `figures.zip` | `reports/figures/` | PDF/PNG figures; the Markdown reports are in git |

The Markdown reports, source, configs and tests are in git. The archives are not; do not add them to git.

Verify every downloaded file against the recorded size and SHA-256 before a rerun:

```bash
python scripts/verify_artifacts.py
```

It prints `OK`, `MISSING` or `MISMATCH` per path and exits non-zero on a failure.

## Tests

```bash
python -m pytest -q
```

The unit suite is self-contained and needs no archives. The reproducibility reruns of the paid stages need the archives above; the stage reports name the exact commands. `tests/test_ledger.py` checks that the committed ledger contains detail rows only (totals are generated locally).

## Stage workflow

1. The team writes a stage prompt for the agent.
2. The agent writes `reports/<stage>.md` with what it did, decisions, tests, spend and open questions; result tables and figures stay ignored and are shared via the archives.
3. Kai and Boqing review the report; a stage is merged only after the other person has read it and the tests pass.

`LOG.md`, `DECISIONS.md` and `reports/cost_ledger.csv` are append-only. See `CONTRIBUTING.md` for branch names, PR rules and the paid-call protocol.

## Research reports, figures and tables

[Team research collection and downloads](research/README.md) · [Boqing's study and main results](reports/B1.md) · [Kai's figures and J6 verification](research/kai/README.md)
