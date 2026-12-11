# Log

Running record of work, commands and spend. Newest entries at the bottom.
Dollar amounts are API spend only, computed from the API's reported input tokens at
$0.042 per 1M input tokens (Jev output tokens are free).

## 2026-12-05

- 17:00 ET — Read `AGENTS.md` and every file in `docs/` (`project6-handout.md`,
  `implementation-plan.md`, `proposal.pdf`, `chung-2026-proxy-models.pdf`).
- Checked §0: running on Windows PC; `TYPESAFE_API_KEY` present in `.env` (not printed);
  Jigsaw `train.csv` present locally; cap $30; per-job approval threshold $10; wildlife
  not available (team answer: skip for J1).
- Verified Jev price at `https://docs.typesafe.ai/models`: `jev-1.13.0` and `jev-1.14.0`
  both $0.042 per 1M input tokens, output free. Pinned `jev-1.13.0`.
- J1 spend so far: **$0.00**.
- 17:21 ET — One real SDK-verification call (`needle.probe_jev`): model reported
  `jev-1.13.0`, 283 input / 20 output tokens, 402 ms, `noul=0.01` for a benign
  text and the toxic predicate. Redacted response in `reports/jev_probe_raw.json`.
  Cost: 283 × $0.042/1M = **$0.0000119**.
- 17:24 ET — Downloaded and normalized the three datasets. Data checks:
  - `toxic`: 50,000 rows, 3,965 positives (7.93%), imbalance 11.61 (Chung: 52K,
    11.61; the 2K gap is the train-split/version difference).
  - `jigsaw`: 159,571 rows; threat 478, identity_hate 1,405, severe_toxic 1,595
    (all match §4 exactly).
  - `dbpedia`: 150,000-row stratified pool from 560,000 train rows (40,000 per
    class); positives: film 10,714, plant 10,714, organism 21,428,
    organization 21,430, person 32,144, place 32,142.
  - Texts truncated to 2,000 chars. Token means (tiktoken estimate): toxic 65.7,
    jigsaw 83.6, dbpedia 74.0.
- 17:25 ET — Built pilot jobs: 22,500 run=1 rows (250 pos + 2,000 neg per
  predicate), 2,500 run=2 stability rows, 250 run=3 probe rows.
  Dry run: **7,777,095 estimated input tokens, $0.3266, ~10.5 min at 16
  concurrency and 450 ms/call**. Below the $1 stage cap and the $10 approval
  threshold, so no approval wait.
- 17:24 ET — Five-call validation of `fill_jev`: 5 ok, 1,946 input / 100 output
  tokens, 0.27 s wall, 18.3 calls/s at concurrency 2. Cost **$0.0000817**.
- J1 spend so far: **$0.0000936** (1 probe + 5 pilot validation calls).
- 17:26 ET — Started the full run=1 pilot at concurrency 16 (22,495 uncached
  rows; 5 already cached from validation).
- 17:27 ET — Run=1 pilot finished: 22,495 calls + 5 validation = 22,500 rows,
  all `ok`; 7,997,322 input tokens; 101.05 s for the 22,495-call run;
  **222.6 calls/s at concurrency 16**; 0 rate-limit (429) responses. Cost
  **$0.3359** (22,500 rows total).
- 17:28 ET — Run=2 stability re-query finished: 2,500 calls, all `ok`,
  887,524 input tokens, 11.70 s, 213.6 calls/s at 16; cost **$0.0373**.
- 17:29 ET — Concurrency-32 probe finished: 250 fresh DBpedia-film negatives,
  all `ok`, 87,543 input tokens, 0.795 s, **314.4 calls/s** (1.41× the 16
  concurrency rate); cost **$0.0037**. No 429s.
- 17:30 ET — Analysis (`reports/j1_pilot_analysis.json`): all 22,500 pilot
  rows `ok`; latency p50 ~67 ms, p95 ~96-131 ms; run=2 flip rate 0-1.2% per
  predicate. Highest AUC: dbpedia.film 0.99995, person 0.9986, plant 0.9983;
  lowest: toxic.toxic 0.8503. High FPR at 0.5 on toxic (27.2%), organism
  (19.4%), severe_toxic (9.3%), place (9.1%); details in `reports/J1.md`.
- 17:31 ET — Full-pass projection (not run): 1,428,713 calls, 509.9M input
  tokens, **$21.42**, 1.78 h at 16 concurrency / 1.26 h at 32. This is above
  the $10 per-job approval threshold, so a full pass would need team approval;
  see DECISIONS.md D-019.
- J1 spend so far: **$0.3769** (1 probe + 22,500 run=1 + 2,500 run=2 + 250
  run=3 calls; 8,972,672 input tokens at $0.042/Mtok). Remaining under the $1
  stage cap: **$0.6231**. Remaining under the $30 project cap: **$29.6231**.

## 2026-12-05 (J2)

- 19:12 ET — Read `AGENTS.md`, `DECISIONS.md`, `LOG.md` and `reports/J1.md`.
  Recorded the team's J2 decisions (D-024–D-031): literal full pass approved for
  up to **$23**, all 10 filters unchanged, DBpedia gold unchanged, concurrency
  32, one question per call, toxic 50K train, stability fixed at 250. Total
  project cap is now **$40**.
- 19:13 ET — Re-checked the price. The official models page still lists
  `jev-1.13.0` at $0.042/Mtok input. The dashboard's $0.36 for J1 implies
  ~$0.0401/Mtok ($0.3589 at $0.040/Mtok vs $0.3769 at $0.042/Mtok); no public
  usage/billing API was found. Ledger reports both prices; the budget guard used
  $0.042/Mtok.
- 19:14 ET — Preflight counting only uncached keys: **1,406,213 calls,
  488,717,518 estimated input tokens, $20.53 at $0.042/Mtok ($19.55 at
  $0.040/Mtok), ~74.5 min at 32**. Below the approved $23, so the pass proceeded.
- 19:16 ET — Started the full pass at concurrency 32 with a sharded resumable
  writer and per-filter budget checks.
- 19:18 ET — `toxic.toxic` full pool done: 47,750 new calls, 16,178,316 input
  tokens, $0.6795 at $0.042/Mtok, 432.5 calls/s, 0 429s, 0 retries.
- 19:24 ET — `jigsaw.threat` done: 157,321 new calls, 57,436,943 tokens,
  $2.4124, 447.6 calls/s, 0 429s.
- 19:30 ET — `jigsaw.identity_hate` done: 157,321 new calls, 59,635,615 tokens,
  $2.5047, 446.8 calls/s, 0 429s.
- 19:36 ET — `jigsaw.severe_toxic` done: 157,321 new calls, 57,744,331 tokens,
  $2.4253, 438.8 calls/s, 0 429s. J2 spend so far: **$8.02** at $0.042/Mtok.
- 19:36 ET — Started the six dbpedia filters (147,750 new calls each).
- 19:42 ET — `dbpedia.film` done: 147,750 new calls, 51,920,997 tokens, $2.1807, 423.9 calls/s, 0 429s.
- 19:47 ET — `dbpedia.plant` done: 147,750 new calls, 51,921,331 tokens, $2.1807, 451.3 calls/s, 0 429s.
- 19:53 ET — `dbpedia.organism` done: 147,750 new calls, 52,063,733 tokens, $2.1867, 448.8 calls/s, 0 429s.
- 19:59 ET — `dbpedia.organization` done: 147,750 new calls, 51,917,063 tokens, $2.1805, 435.3 calls/s, 0 429s.
- 20:04 ET — `dbpedia.person` done: 147,750 new calls, 51,922,759 tokens, $2.1808, 435.5 calls/s, 0 429s.
- 20:10 ET — `dbpedia.place` done: 147,750 new calls, 51,918,596 tokens, $2.1806, 441.4 calls/s, 0 429s.
  Full pass complete: **1,406,213 new calls, 502,659,684 input tokens,
  $21.1117 at $0.042/Mtok ($20.1064 at $0.040/Mtok), 3,191 s (53.2 min),
  440.7 calls/s, 0 HTTP 429s, 0 retries**, all `ok`. Shards merged; cache now
  **1,431,463 rows** (1,428,713 run=1 + 2,500 run=2 + 250 run=3).
- 20:11 ET — S5 completed. Natural prevalence at threshold 0.5: e.g. toxic
  precision 0.200 / recall 0.804 / F1 0.320; jigsaw severe toxic precision
  0.093 / recall 0.969; dbpedia film 0.987 / 0.990, plant 0.987 / 0.983,
  organism 0.465 / 0.973. The S5b yes-rate at p=0.1% is 18.8% on organism,
  9.7% on place, 9.7% on severe_toxic, but only 0.2% on film/plant.
- 20:11 ET — Figures and `reports/cost_ledger.csv` written. Ledger: J1
  **$0.3769** / **$0.3589**, J2 **$21.1117** / **$20.1064**, grand
  **$21.4886** / **$20.4653**. J2 stayed under the approved $23; cumulative
  under the $40 cap leaves **$18.5114** at the official rate ($19.5347 at the
  billed rate).
- 21:48 ET — J2 addendum computed from cached per-call records and logs only;
  **no new API calls**. Timing: p50 67.6 ms, p95 109.8 ms, p99 171.0 ms;
  serial 101,630.9 s vs wall 3,191.0 s at concurrency 32 (440.7 rows/s).
  Ranking/calibration: PR-AUC 0.308–0.999 across filters, Brier 0.0014–0.1779,
  ECE@10 0.0097–0.2891; reliability figure written. Per-cell PR-AUC and
  $/TP added; natural cost is ~$0.0150 per 1K rows; median fixed overhead is
  **269 input tokens/call**, about **75.52%** of Jev spend (tiktoken-based
  approximation). `reports/J2.md` Section 13 appended.

## 2026-12-05 (J3)

- 22:26 ET — Read the brief/decisions/log/reports. Checked hardware: Intel
  Core i7-14700KF (28 logical processors), 64 GB RAM, NVIDIA RTX 4090 (24 GB),
  driver 591.86 / CUDA 13.1. `nvidia-smi` and `torch.cuda.is_available()` both
  work in the sandbox.
- 22:30 ET — `uv` was not on PATH; installed uv 0.13.13 standalone, created a
  clean `.venv` (Python 3.13.7) and installed the pinned environment with
  `torch==2.9.1+cu130`, `sentence-transformers==5.1.0`,
  `transformers==4.57.6` (4.57.0 was yanked). `requirements.txt` is a full
  `uv pip freeze` (79 lines). Torch reports CUDA 13.0 and bf16 support.
- 22:36 ET — Embedded all pools from `models/embeddinggemma-300m` offline,
  bfloat16 activations, float16 storage, 768 dims, L2-normalized, batch 128:
  toxic 50,000 rows in 57.4 s (870.3 rows/s), jigsaw 159,571 in 259.6 s
  (614.7 rows/s), dbpedia 150,000 in 155.6 s (963.9 rows/s); peak 11.32 GB.
  Total 472.7 s (760.7 rows/s). No NaNs; stored norms 0.99975–1.00025.
- 22:45 ET — Built the Oracle/Meter/Evaluator harness and S1/S2/S5/S5b.
  One-cell S2 debug passed; started the full grid (45 cells × 5 table seeds ×
  20 run seeds × n=200/1000 = 9,000 runs).
- 23:14 ET — Full S2 grid finished in 1,755.5 s (29.3 min): 7,198 accepted,
  1,792 one-class, only 10 low-accuracy fallbacks; 4,628 false accepts.
  S5/S5b and H1 tables written; separability/CV-AUC computed; figure and
  `reports/J3.md` written.
- J3 spend: **$0.0000** (no Jev/LLM calls; local GPU only). Cumulative remains
  **$21.4886** at the $0.042/M list price ($20.4653 billed), with **$18.5114**
  left under the $40 cap at the list price.

## 2026-12-06 (J4)

- 14:48 ET — Read `AGENTS.md`, `DECISIONS.md`, `LOG.md` and `reports/J1.md`,
  `J2.md`, `J3.md`; recorded J4 decisions (D-042–D-057).
- 15:06 ET — Coverage test first: N=100,000, p ∈ {0.1, 1, 10}%, 1,000 trials,
  7 budgets, Beta(6,2) positives / Beta(2,6) negatives; minimum coverage
  **0.999** (all pass). No grid was run before this.
- 15:07 ET — Embedded the 10 filter seed texts locally (same model, Classification
  prompt, bfloat16/float16).
- 15:11–15:29 ET — Full S3 grid: 45 cells × 5 table seeds × 20 run seeds × n=200/1000
  × 7 budgets = **63,000 certification rows** in 17.4 min. Fixed an alignment bug in
  the audit-score/U-index mapping before this run (the first S3 attempt was
  discarded).
- 15:12–15:48 ET — S4 grid at 5 table seeds × 4 run seeds (D-050), 900 runs:
  checkpoints 200/500/1000, 3 × 7 certification rows per run; 18,900 rows.
  5×20 was projected at ~2.7 h, over the 2-hour cap.
- 15:48–15:50 ET — Analysis: F2/F3, decision accuracy, comparison, H1 bins,
  Chung macro-F1, compute medians; `reports/J4.md`.
- J4 spend: **$0.0000**; cumulative unchanged.
- 20:54 ET — J4b read the brief/decisions/log/J4. S2 can be corrected from
  saved J3 fields; S3/S4 lacked the would-be audit counts, so their
  certification code was re-evaluated on exactly the same tables/seeds.
- 20:55–21:18 ET — S3 re-evaluation (63,000 rows) finished; S4 followed
  20:55–21:42 ET (18,900 rows). No new sampling, no API calls.
- 21:42 ET — Corrected decision rates, all-proxy toxic macro F1, method/by-p
  CSVs and report sections 6/10; 36 tests pass.
- J4b spend: **$0.0000**; cumulative unchanged.

## 2026-12-09 (J4c)

- 17:13 ET — Read `AGENTS.md`, `DECISIONS.md`, `LOG.md` and `reports/J4.md`;
  defined D-059 to supersede D-058's fallback-safe false-reject rule.
- 17:20–17:40 ET — Recomputed derived metrics from the saved J4/J4b parquet:
  rejection-based false rejects, clearly-good (≥0.95) rates, accept precision,
  natural-table Chung macro F1, S4 discovery/found recall, success-direction
  H1 AUCs. No S3/S4 rerun and no new sampling; all needed would-be fields
  were saved in J4b.
- 17:40 ET — Updated report sections 2, 4–6, 9, 10, 14–15 and the matching
  CSVs; replaced the three J4 metric tests.
- J4c spend: **$0.0000**; cumulative unchanged.

## 2026-12-09 (J6)

- 20:55 ET — Read `AGENTS.md`, `DECISIONS.md`, `LOG.md`, `reports/J5.md`;
  recorded D-066–D-071: same DeepSeek model/prompt, full pass, $25 J6 cap
  (project cap $55), prompt B, J5 answers, dual scoring.
- 20:58–21:06 ET — Pre-flight dry run: 500,571 pending rows, 63.5M input
  tokens, **$20.26 peak**; under the $25 ceiling. Two single-process attempts
  were killed before their first 5,000-call flush (unlogged spend reserved).
- 21:06–22:29 ET — Full pass at C32, split into four filter workers:
  **500,571 new calls**, all `ok`, 64,821,559 input / 500,571 output; known peak
  usage **$20.0472**; 0 parse errors, 0 HTTP errors, 0 429/5xx; model
  `deepseek-flash`. Wall 02:07–03:25 UTC (peak window; no pause).
- 21:11–21:33 ET — Prompt B: first 2,250 calls had an extra sentence and
  were discarded; the exact Boqing-B wording was re-run on 2,250 rows
  (369,746 input / 2,250 output; **$0.1136** peak). Old B run **$0.0588**.
- 22:33–23:17 ET — DeepSeek-oracle replay on the 17 J3/J4 cells (same
  tables/seeds; S2 n=200/1,000, S3 n=1,000, S4 checkpoint 1,000, S5b):
  **17,807 run rows**, 289 method/budget cells. Gold read only by the evaluator.
- 23:20 ET — Label quality, prompt-B and replay analysis written:
  toxic TPR/FPR 0.843/0.331, film 0.995/0.016; prompt B 0.848/0.342;
  S2 toxic-natural macro F1 vs gold 0.546 (gold-oracle 0.740, Chung 0.653).
  Full tests: **40 passed**.
- J6 spend: **$20.7196** ($20.0472 full pass + $0.1724 prompt B + $0.5000
  aborted-attempt reserve). Cumulative J1–J6 **$42.3919**; $12.6081 under
  the raised $55 cap. Boqing's ¥18.0417 remains separate.

## 2026-12-09 (J5)

- 17:23 ET — Read `AGENTS.md`, `DECISIONS.md`, `LOG.md`, `reports/J4.md`;
  recorded D-060–D-065: DeepSeek V4.1 Flash, prompt v1, $0.50 pilot cap,
  own toxic labels, four-filter split, large-table cut.
- 17:24 ET — One real DeepSeek probe: HTTP 200, `deepseek-flash`,
  70 input / 1 output tokens, content `yes`; redacted response saved.
- 17:25–17:31 ET — 9,000-row four-filter pilot at concurrency 16:
  all `ok`, 1,139,559 input / 9,000 output tokens, 366 s;
  cost **$0.1763** off-peak. A 400-row C32 probe added 47,823 / 400
  tokens and cost **$0.0074**; no 429s or 5xx.
- 17:31 ET — One-call probe + pilot + C32 total J5 spend:
  **$0.1838** off-peak ($0.3675 peak-equivalent); under the $0.50 cap.
- 17:33 ET — Full-pass dry run only: 509,571 calls, 65.68M input tokens,
  $20.32 peak / $10.16 off-peak; no full pass.
- 17:43–17:55 ET — Embedded the 630,000-row DBpedia train+test corpus
  (560k / 70k) with J3's model, prompt and bfloat16/float16:
  661.5 s, 952 rows/s, peak 4.93 GB, no NaN.
- 17:56 ET — Started the 72-cell matches-per-table grid (360 nominal tables;
  S2/S3 5×20, S4 5×4 below 250k; N ≥ 250k cut to 5×10/5×2, D-065).
  Split into four filter processes because a single-process projection was ~6.5 h.
- 19:10 ET — Grid finished: 70 feasible cells / 350 tables, **55,460 run
  rows**, 5,900 S2 runs, 5,900 S3 runs and 1,180 S4 runs. Two person/N=500k
  cells were infeasible (495,000 negatives available; 499,500 and 497,500
  needed) and are logged in `reports/j5_infeasible.csv`; no fabricated rows.
- 19:10 ET — J5 analysis and figure written; `reports/j5_cells.csv` has 210
  rows and `reports/j5_by_k.csv` has 33 K/method rows. Full tests: 39 passed.
- J5 spend: **$0.1838** off-peak (**$0.3675** peak-equivalent), under the
  $0.50 pilot cap; cumulative J1–J5 **$21.6723** at the list price. Boqing's
  reported ¥18.0417 is a separate, not-yet-ledgered line.

## 2026-12-11 · Research publication

- Boqing assembled the [team research collection](research/README.md) and verified Kai's supplied outputs. The publication used zero new model API calls. The stage report and file index link the figures and aggregate tables to their source studies.

## 2026-12-10 (J7)

- Preflight on `kai/j7`: tracked tree clean after R2/J7 scaffolding; `AGENTS.md` holds the $55 cap.
- Jev coverage check: 45 J3/J4 cells × 5 table seeds × all 10 filters, no missing row.
- Timed one cell (154.3 s); projected 1.93 h, kept S4 5×4. Full replay **5,883 s**, **48,683 raw runs / 46,800 after one-class S3 de-duplication**; no paid calls.
- Wrote J7 CSVs, `j7_oracle_noise_s3/s4` figures and the shared `j7-results.zip`; no API spend.
- Full tests: **46 passed**; artifacts verify: **22 OK**.
- J7 spend: **$0.0000**; cumulative unchanged at **$42.3919**, $12.6081 under the $55 cap.

## Matched film size replay and merged report

Boqing replayed the same 0.1% film query at three table sizes in 75 paired runs from the existing DeepSeek cache. Incremental API calls and spend were zero. The merged manuscript, data, scripts and exhibit index are in the report directory. [Experiment record](reports/B2.md) · [Reproduction guide](report/REPRODUCE.md)
