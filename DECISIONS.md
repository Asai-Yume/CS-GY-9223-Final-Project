# Decisions

Format: `D-NNN` — decision. Reason. Date. Status.
Research decisions (predicate wording, prompts, model versions, grids, sample sizes) are
only changed here, never silently.

## Stage J1

**D-001 — Stage J1 reorders the brief's milestones: Jev baseline first.**
The team asked for strategy S5 (Jev yes/no on every row) before M0–M2. This stage builds
only the J1 slice: setup, the three available datasets, the table builder, the Jev label
cache/filler, the pilot and its analysis. Milestones M0–M6 are not otherwise renumbered;
J1 is an inserted stage. Reason: the professor's feedback asks for the zero-training Jev
baseline as the outside comparison. Date: 2026-12-05.

**D-002 — Wildlife is not used in J1.**
AGENTS.md §0 has the wildlife row blank (`yes / no, path ____`) and no wildlife files were
present. The team answered "No — skip wildlife for J1" on 2026-12-05. J1 therefore covers
`toxic`, `jigsaw` and `dbpedia`. Wildlife remains required for the final benchmark if the
data becomes available (the handout's nuanced-predicate dataset); this is an open question,
not a silent drop. Date: 2026-12-05.

**D-003 — Jev is pinned to `jev-1.13.0` at $0.042 per 1M input tokens.**
The TypeSafe models page (`https://docs.typesafe.ai/models`, fetched 2026-12-05) lists
`jev-1.13.0` and `jev-1.14.0`, both at $42 per Btok = $0.042 per Mtok input; output tokens
are free. `jev-1.13.0` is still offered, so the brief's pin stands. Every call logs the
model string the API reports, so an alias change is visible. Date: 2026-12-05.

**D-004 — Dataset scope and sources for J1.**
- `toxic`: HF `mteb/toxic_conversations_50k`, `train` split (50,000 rows). The dataset also
  has a 50,000-row `test` split; the brief says "check splits" and Chung reports 52K. We use
  `train` only and report the size/imbalance difference against Chung's 52K/11.61.
- `jigsaw`: the local Kaggle `train.csv` (159,571 rows), copied to `data/raw/jigsaw/train.csv`.
- `dbpedia`: HF `fancyzhx/dbpedia_14`, `train` split (560,000 rows, 40,000 per class);
  a seeded 150,000-row stratified pool is drawn from it.
Reason: exactly the sources named in §4. Date: 2026-12-05.

**D-005 — DBpedia pool allocation.**
150,000 rows over 14 classes: `floor(150000/14) = 10,714` per class, with the remaining 4
rows assigned to the first four classes in the dataset's feature order (10,715 each). The
draw is seeded with seed 0. Class ids are resolved from the dataset's `ClassLabel` feature
names at load time, never hard-coded. Reason: exact pool size, deterministic and stratified.
Date: 2026-12-05.

**D-006 — `row_id` conventions.**
- `toxic`: `toxic:<split_index>`.
- `jigsaw`: `jigsaw:<original Kaggle id>` (the `id` column is unique).
- `dbpedia`: `dbpedia:<original train index>` before sampling.
These are stable across reruns and are the cache keys. Date: 2026-12-05.

**D-007 — `subtype` column.**
For DBpedia it is the ClassLabel name of the row (e.g. `Film`, `Company`); for toxic and
jigsaw it is the empty string. This is the only evaluation-only field and never enters a
strategy. Date: 2026-12-05.

**D-008 — Texts are truncated to 2,000 characters in the processed parquet.**
Applied before writing `data/processed/<dataset>.parquet`, so every downstream model and
token count sees the same text. This follows §4. Date: 2026-12-05.

**D-009 — Table builder semantics.**
`make_table` draws exactly `round(p*N)` positives uniformly from the pool's positives, then
draws the rest from the pool's negatives (for union predicates, negatives are rows outside
all k classes). For k > 1 the natural subtype mix is preserved and recorded. If the pool has
fewer than `round(p*N)` positives the cell is infeasible: `make_table` returns `None` and
logs the reason by default, or raises `InfeasibleCellError` when `on_infeasible="raise"`.
All J1 grid values make `p*N` integral, so Python's banker's rounding is not exercised.
Date: 2026-12-05.

**D-010 — Label-cache key includes `run`.**
§5 lists the key as `(dataset, predicate_id, row_id, source, model, prompt_id)` with `run`
as a column. The stability check needs run=1 and run=2 for the same row, so the physical key
is `(dataset, predicate_id, row_id, source, model, prompt_id, run)`. A cache read for a
given run never returns another run's value, and no key is ever re-queried. Date: 2026-12-05.

**D-011 — Token measurement.**
Pilot tokens are the `usage` input-token counts returned by the Jev API for each call. For
pre-pilot dry runs and the dataset statistics table we use `tiktoken`'s `cl100k_base` as an
estimator and label it an estimate; it is not Jev's tokenizer. Jev output tokens are free
but are still logged. Date: 2026-12-05.

**D-012 — Pilot sampling.**
Per predicate: up to 250 gold positives and 2,000 gold negatives, seed 0, drawn without
replacement from the processed pool. DBpedia negatives are rows with gold=0 for the union
predicate, which excludes all k classes by construction. The run=2 stability set is 250
rows sampled uniformly from that predicate's run=1 pilot rows, seed 0. Date: 2026-12-05.

**D-013 — Throughput probe.**
The main pilot runs at concurrency 16. If the SDK reports no 429/rate-limit errors, a
single 250-row probe at concurrency 32 is run on fresh rows; it is reported as a probe only
and is not mixed into the main pilot's quality analysis. Date: 2026-12-05.

**D-014 — J1 makes no LLM or embedding calls.**
No `fill_llm.py`, no embedding cache, no full Jev pass. Only the single SDK-verification
call, the pilot and the stability/probe calls are paid. Date: 2026-12-05.

**D-015 — Spend accounting.**
Dollars are computed as `input_tokens * 0.042 / 1e6` (output free), accumulated from the
API's own usage fields, not from an estimate. `LOG.md` keeps the running total. The J1 cap
is $1, below the $10 per-job approval threshold and far below the $30 total cap.
Date: 2026-12-05.

**D-016 — Datasets are fetched over plain HTTP, not through the HF hub client.**
The Hugging Face hub downloader uses temp files and symlinks under the cache;
the Windows sandbox denies creating those temp entries, and `tempfile.mkdtemp`
under the workspace produces an unreadable directory. We download the same
canonical files directly (`mteb/toxic_conversations_50k` `train.jsonl`,
`fancyzhx/dbpedia_14` `train-00000-of-00001.parquet`) into `data/raw/` with
`requests`. This does not change the source data or the predicates. The DBpedia
ClassLabel names are read from the dataset card's declared features
(`cardData.dataset_info.features[label]`), not hard-coded. Date: 2026-12-05.

**D-017 — Toxic uses the 50,000-row train split; Chung's 52K is a version/split difference.**
`mteb/toxic_conversations_50k` has 50,000 rows in each of `train` and `test`.
We use `train` only. It has 3,965 positives and 46,035 negatives, an imbalance
of 11.61, which matches Chung et al. Table 3 exactly. Chung reports 52K rows;
the 2K gap is a dataset-version/split difference, not a filtering choice, and
the imbalance is unchanged. Date: 2026-12-05.

**D-018 — DBpedia gold labels are the dataset's topic labels, including known label noise.**
The pilot's error examples expose rows whose DBpedia-14 class disagrees with the
article (e.g. `BMW Motorsport` and `NYSE Technologies` are labelled `Plant`;
`Master of Arts` is labelled `EducationalInstitution`). We do not relabel them:
§4 defines gold as the dataset class, and changing it would silently change the
benchmark. The report flags this as a data-quality caveat; any relabeling needs
the team's approval and two annotators. Date: 2026-12-05.

**D-019 — The full Jev pass is projected at ~$21.42, above the $10 per-job threshold.**
Measured Jev input is ~350 tokens per (row, predicate), not the ~170 assumed in
§5, because each call carries a fixed ~275-token instruction/format overhead.
1,428,713 calls × measured per-predicate tokens = 509.9M tokens = $21.42 at
$0.042/Mtok. One call per (row, predicate) is the literal S5 baseline. Batching
several predicates of the same row into one multi-question request would share
the state tokens and is a promising optimization, but it changes the baseline
and is not modeled here. J1 does not run the full pass. Date: 2026-12-05.

**D-020 — High Jev FPR on broad predicates is a finding, not a bug; wording is unchanged.**
At threshold 0.5 the pilot FPR is 27.2% on `toxic.toxic`, 19.4% on
`dbpedia.organism`, 9.3% on `jigsaw.severe_toxic`, and 9.1% on
`dbpedia.place`. The `organism` false positives are mostly footballer
biographies: Jev reads "living organism" as including humans, while the gold
classes are Animal + Plant only. We keep the §4 wording for J1 and report the
mismatch. Changing it (e.g. "non-human living organism" or adding Person
classes) is a research decision for the team. Date: 2026-12-05.

**D-021 — The stability re-query is 250 rows per predicate, not 1,000.**
§5 says 1,000; the J1 task says 250. Stage instructions override the brief, so
run=2 re-queries 250 uniformly sampled run=1 rows per predicate (2,500 calls
total). Date: 2026-12-05.

**D-022 — Five pilot rows were used to validate `fill_jev` before the full run.**
The first five live calls at concurrency 2 confirmed cache writes, status
fields and token logging. They are part of the run=1 pilot (already cached when
the full run started), so no extra rows were added and no calls were repeated.
Date: 2026-12-05.

**D-023 — The concurrency-32 probe is 250 fresh rows, run=3, excluded from quality.**
No 429 surfaced in the run=1 request log and all run=2 statuses were `ok`, so a 250-row
fresh DBpedia-film negative probe ran at concurrency 32. It measures throughput only
and is not used in the pilot quality or stability analysis. Date: 2026-12-05.

## Stage J2

**D-024 — The team approved the literal full Jev pass for up to $23 in J2.**
One call per (row, filter) on toxic, jigsaw and dbpedia. The approval replaces the
$10 per-job threshold for this job only; the project total cap is now $40. If a
paid step would take the stage past $23, stop and report an estimate before
spending. Date: 2026-12-05.

**D-025 — All 10 filters keep their §4 wording.**
`dbpedia.organism` and `dbpedia.place` are kept exactly as worded; the known
wording/label mismatch (D-020) stays documented. Alternative wordings are a
later ablation, not part of J2. Date: 2026-12-05.

**D-026 — DBpedia gold labels stay as-is.**
The dataset's topic labels remain gold, including the noise documented in D-018.
No relabeling in J2. Date: 2026-12-05.

**D-027 — J2 runs at concurrency 32, one question per call.**
No batching. Toxic is the 50,000-row train split. The stability check stays at
250 rows and no more stability runs are made. Date: 2026-12-05.

**D-028 — Price check: official list is $0.042/Mtok; J1's dashboard charge implies ~$0.040/Mtok.**
The official TypeSafe models page re-checked on 2026-12-05 still lists
`jev-1.13.0` at $42/Btok = $0.042/Mtok input, output free. The team's dashboard
shows $0.36 billed for J1, while J1's 8,972,672 input tokens cost $0.3769 at
$0.042/Mtok and $0.3589 at $0.040/Mtok. The implied rate is $0.0401/Mtok, so the
effective billed rate is probably $0.040/Mtok (promo, plan, or rounding), but this
is not confirmed by a public API. The ledger reports both prices; the J2 budget
guard uses the higher $0.042/Mtok rate conservatively. Date: 2026-12-05.

**D-029 — The full pass uses append-only parquet shards, merged after the run.**
Rewriting the whole 1.4M-row cache after every flush would be O(n²). J2 writes
each flush to `cache/labels/shards/part-*.parquet`, checks keys from the base
cache plus all shards, and merges the shards into `cache/labels/jev.parquet`
once the pass finishes. A crash keeps the flushed shards and the next run skips
their keys; no cached key is re-queried. Date: 2026-12-05.

**D-030 — S5 is threshold 0.5; 0.3 and 0.7 are analysis only.**
Natural-prevalence metrics use the full pools and threshold 0.5. The prevalence
grid uses N=100,000, 5 table seeds (0–4) per cell, and the §4 p grids; jigsaw
threat's 0.5% and 1.0% cells are infeasible (478 positives < 500/1,000) and are
skipped. Toxic stays at natural prevalence. Date: 2026-12-05.

**D-031 — The cost ledger separates J1 reuse from J2 new calls.**
J1 pilot tokens are charged under `stage=J1, purpose=pilot`; J2 full-pass rows
count only calls not already cached. A full-pass table's total quality cost
therefore combines the J1 pilot row and the J2 full-pass row, with no double
counting. Both $0.042/Mtok and $0.040/Mtok columns are reported. Date: 2026-12-05.

## Stage J3

**D-032 — J3 makes no paid API calls.**
The stage uses the saved Jev cache, the local embedding model and CPU
scikit-learn only. No Jev or LLM calls are made. Date: 2026-12-05.

**D-033 — J3 uses a clean uv environment with the CUDA 13.0 torch build.**
`uv` was not on the PATH; uv 0.13.13 was installed standalone in the workspace.
A clean `.venv` (Python 3.13.7) was created with `uv venv` and installed from a
frozen `requirements.txt`: `torch==2.9.1+cu130`, `sentence-transformers==5.1.0`,
`transformers==4.57.6`, `huggingface-hub==0.36.2`, plus the pinned project
dependencies. The host has an RTX 4090 (24 GB), driver 591.86 / CUDA 13.1;
torch reports CUDA 13.0 and `torch.cuda.is_bf16_supported() == True`.
CPU: Intel Core i7-14700KF, 28 logical processors; RAM 64 GB. Date: 2026-12-05.

**D-034 — Embeddings come from the local `models/embeddinggemma-300m` folder, offline.**
No Hugging Face hub client is used; `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`
and `local_files_only=True` are set. The model card's Classification prompt
`task: classification | query: {content}` is applied via the model's
`prompt_name="Classification"`. Activations use **bfloat16** (the card forbids
float16 activations); saved vectors are float16 and L2-renormalized, 768 dims.
Batch size is **128**: 512 technically fit but consumed 23.9/24 GB and ran
slower; 128 had stable headroom and the best measured throughput. Date: 2026-12-05.

**D-035 — The new toxic prevalence grid is N=40,000.**
p ∈ {0.1, 0.5, 1, 5}% with 5 table seeds and 20 run seeds per cell. N=100K is
impossible because the toxic pool is 50K. Toxic natural prevalence remains the
full 50K table. Date: 2026-12-05.

**D-036 — S2 grid and seed design.**
The J2 jigsaw/dbpedia cells keep N=100K and table seeds 0–4. Toxic natural and
the new 40K grid are added. Every cell has 5 table seeds × 20 run seeds for each
n ∈ {200, 1000}; the same run seed generates one permutation per table, and
n=200 uses its first 200 rows while n=1000 uses its first 1000, so the samples
are nested. Date: 2026-12-05.

**D-037 — Harness split: Oracle, Meter, Evaluator.**
Strategies receive only row ids, embeddings and an Oracle. S1/S2 use
`oracle=gold`; the gold map is held by the Oracle. The Meter caches labels and
charges each (row, phase) once, with one label unit = 1.0. The Evaluator is the
only code that reads the gold map for metrics. Date: 2026-12-05.

**D-038 — S5b is a perfect-verifier preview, not an LLM run.**
For each cell, Jev's yeses are checked against gold; the output is the true
positives among them. Recall = Jev recall, precision = 1.0, verification labels
= number of Jev yeses, Jev calls = N. This is the upper bound on S5b and costs no
API calls. Date: 2026-12-05.

**D-039 — Paper cost reporting uses exact list-price dollars.**
The paper reports exact input tokens and dollars at the TypeSafe list price
($0.042/M); the dashboard-billed total is reported separately. The cost ledger
keeps both the $0.042/M and $0.040/M columns. Date: 2026-12-05.

**D-040 — Separability and balanced CV-AUC definitions.**
For each filter, let μ1 and μ0 be the class centroids in the 768-d embedding
space and let `within = mean_i ||x_i − μ_{y_i}||²` over all rows. Chung's
separability is `||μ1 − μ0|| / within` (centroid distance divided by mean
within-class squared distance). The balanced CV-AUC uses all positives if fewer
than 1,000, the same number of negatives (balanced), 5-fold stratified
LogisticRegression(class_weight="balanced", max_iter=1000), and out-of-fold
ROC-AUC. Date: 2026-12-05.

**D-041 — J3 filters, DBpedia gold and the wildlife skip are unchanged.**
All 10 §4 filter wordings stay; the DBpedia topic labels stay gold; wildlife is
still not available. Wording variants remain a later ablation. Date: 2026-12-05.

## Stage J4

**D-042 — S2 remains exactly Chung's in-sample gate; S3 is a separate strategy.**
S2 is not modified or replaced. Certification is added as S3 with the same
training sample (same run seed) and replaces only the in-sample accept/fallback
decision. S2 and S3 are reported side by side. Date: 2026-12-06.

**D-043 — Both n = 200 and n = 1000 are kept for S2 and S3.**
The J3 grid and seed design are unchanged. No n is dropped. Date: 2026-12-06.

**D-044 — S5b with a real LLM verifier waits for the LLM stage.**
The team will set its budget from an estimate then. J4 keeps only the J3
perfect-verifier preview (gold checks Jev's yeses) and makes no LLM calls.
Date: 2026-12-06.

**D-045 — No cleaned DBpedia subset, no toxic-grid extension, wildlife stays skipped.**
The D-018/D-026 label-noise caveat stays documented; no relabeling. The J3 toxic
40K grid is unchanged; no new prevalence cells. Wildlife is still unavailable.
Date: 2026-12-06.

**D-046 — Keep the 5-thread table-seed parallelism and report compute time.**
Each cell runs its five table seeds in a `ThreadPoolExecutor` (the sandbox blocks
joblib's named-pipe pools). Every S3/S4 run records its compute seconds; the
report gives medians for S2, S3 and S4. Date: 2026-12-06.

**D-047 — Certification uses the §7 procedure with δ/5 Bonferroni bounds.**
R* = 0.90, δ = 0.05. Strata are A and the rejected R1/R2/R3/R4 (1/4/15/80%);
allocation is min(N_h,20) + proportional N_h·sqrt(m_h(1−m_h)) with caps and
redistribution; one-sided Clopper–Pearson at δ/5; accept if Recall_LB ≥ R*.
Date: 2026-12-06.

**D-048 — Audit counts are drawn from the exact hypergeometric count law.**
Uniform sampling without replacement inside a stratum has a hypergeometric
positive count. S3/S4 audit the count distribution rather than materializing up
to 50K row ids per budget; this is the same count law and is what makes 63K
certification runs tractable. Audit labels are never fed back into S3/S4
training or discovery. Date: 2026-12-06.

**D-049 — Coverage test passed before any grid.**
Synthetic N=100,000 tables, p ∈ {0.1, 1, 10}%, 1,000 trials each, 7 audit
budgets, class-conditional scores Beta(6,2) for positives and Beta(2,6) for
negatives, no pre-certification labels. Minimum coverage was **0.999** (all p
above 0.95), so the grid was allowed to run. Date: 2026-12-06.

**D-050 — S4 uses 5 table seeds × 4 run seeds, not 5 × 20.**
The measured S4 cell time at 5×4 is 43.4 s; at 5×20 the same cell projects to
~3.6 min, and 45 cells to ~2.7 h, over the 2-hour cap. The allowed 5×4 grid is
used (900 runs) and this choice is recorded. S3 keeps 5×20. Date: 2026-12-06.

**D-051 — S4 batch composition.**
Batch 1 is 25 most-similar-to-filter-text rows + 25 uniform random rows. Later
batches, once both classes are present, are 42 top-scored unlabeled rows + 8
uniform random rows (85/15 of 50; the integer split is 42/8). Until both classes
are present, each later batch is the next 50 most-similar unlabeled rows.
Date: 2026-12-06.

**D-052 — S4 comparison uses checkpoint B=1000.**
The comparison table's S4 columns use the 1,000-discovery-label checkpoint at
audit budgets 2,000 and 20,000. Section 5 reports all three checkpoints
(200/500/1,000), and the full per-checkpoint CSV is committed. Date: 2026-12-06.

**D-053 — One-class S3/S4 runs fall back to all oracle labels.**
If the training/discovery labels contain only one class, no proxy can be fit.
The run buys all remaining oracle labels, outputs all oracle positives, and is
tagged one-class. This matches S2's one-class behavior. Date: 2026-12-06.

**D-054 — Certification at a checkpoint works on a copy of the state.**
S4 computes certification from the saved discovery state and never adds audit
labels to the trajectory. The audit sample is excluded from discovery labels by
construction (U = unlabeled rows) and is not written back. Date: 2026-12-06.

**D-055 — Filter texts are embedded once with the row model and prompt.**
The 10 §4 texts are embedded with the local EmbeddingGemma-300m, the
Classification prompt, bfloat16 activations and float16 storage; the vectors and
metadata are in `cache/embeddings/filter_texts.npy` and
`filter_texts_meta.json`. Date: 2026-12-06.

**D-056 — J4 makes no paid API calls.**
No Jev or LLM calls; all labels are oracle=gold; embeddings are local GPU.
Date: 2026-12-06.

**D-057 — H1 follow-up bins and macro F1.**
S2 failure is binned by n_pos 0–2, 3–5, 6–10, 11–20, >20; within-bin AUCs are
reported only where both outcomes exist. The macro-F1 definition and its delivered-output
sample were superseded by D-058. Date: 2026-12-06.

**D-058 — J4b corrects decision truth and the Chung macro-F1 sample.**
Decision accuracy is judged on the output each method would deliver **if it accepted**:
S2 = sample positives + proxy positives on the remaining rows; S3/S4 = known positives +
accepted stratum minus audited negatives + audited positives in rejected strata. One-class
runs have no proxy and are excluded from both rates and counted separately. False accept =
accepted bad / all bad proxy runs. Its false-reject rule (a fallback can never be a false
reject) is **superseded by D-059**. S2 was recomputed from the saved J3 fields. S3/S4 were
re-evaluated on exactly the same tables and seeds only because the would-be audit counts
(accepted-stratum positives and audited rejected positives) were not saved in J4; no new
sampling or paid calls. Date: 2026-12-06.

**D-059 — J4c replaces the false-reject rule and restricts Chung to the natural table.**
A run with a proxy that the method rejected (and therefore fell back) is a **false reject**
if its would-be recall is ≥0.90, even though the delivered fallback output is perfect.
One-class runs remain excluded from both rates. Report false accept = accepted bad / all
bad proxy runs; false reject = rejected good / all good proxy runs; the false-reject rate
among clearly good runs (would-be recall ≥0.95); and accept precision = accepted good / all
accepted. The Chung macro F1 is computed on the natural toxic table only (50,000 rows,
7.93%, 100 runs per n); the old 0.724/0.640 and J4b's 0.638/0.639 are pooled all-five-toxic-
tables numbers and must be labelled as such. H1 within-bin AUCs are reported in the success
direction. Date: 2026-12-09.

## Stage J5

**D-060 — DeepSeek V4.1 Flash is the J5 LLM oracle.**
Model name `deepseek-flash` (backend version `DeepSeek-V4.1-Flash-1017`), OpenAI-format
base URL `https://api.deepseek.com`, non-thinking mode (`thinking: {"type": "disabled"}`),
temperature 0, `DEEPSEEK_API_KEY` from `.env` and never printed. Official pricing checked
2026-12-09 at https://api-docs.deepseek.com/quick_start/pricing/ : off-peak cache-miss
input **$0.15/M**, output **$0.60/M**; peak input **$0.30/M**, output **$1.20/M**; cache-hit
input $0.003/M off-peak and $0.006/M peak. Budgets use the peak rate conservatively.
Reason: the team chose the model Boqing used, after confirming it is still offered.
Date: 2026-12-09.

**D-061 — Prompt v1 is the single §4 filter template.**
One filter per call, exact §4 predicate text, a minimal system instruction and a strict
`Answer yes or no only` user prompt; no reasoning, no few-shot examples, no per-filter
wording changes. The same template is used for all four filters. Date: 2026-12-09.

**D-062 — J5 may spend at most $0.50 on DeepSeek, pilot only.**
The one-call probe and the four-filter pilot are capped at **$0.50**; no full pass runs.
Any full-pass estimate is a dry run only and waits for team approval. Date: 2026-12-09.

**D-063 — Toxic labels are ours.**
Toxic gets its own DeepSeek labels in `cache/labels/deepseek.parquet`; Boqing's round-1
labels are not reused or copied into our cache. Date: 2026-12-09.

**D-064 — Labeling split.**
This repo labels toxic, Jigsaw threat, DBpedia film and DBpedia organism. Boqing labels
Banking77 later with the same script; no other labels are claimed here. Date: 2026-12-09.

**D-065 — J5 grid cut for large tables if the grid exceeds four hours.**
The matches-per-table grid uses 5 table seeds × 20 run seeds for S2/S3 and 5×4 for S4.
If the projected runtime exceeds four hours, tables with N ≥ 250,000 are cut to 5×10
(S2/S3) and 5×2 (S4), never below those values; smaller tables keep the full run counts.
The cut is recorded in the report. Date: 2026-12-09.

## Stage J6

**D-066 — J6 uses the same DeepSeek V4.1 Flash labeler as J5.**
API model `deepseek-flash` (backend `DeepSeek-V4.1-Flash-1017`), non-thinking,
temperature 0, prompt v1. No dated alias was offered. Every response's reported model is
logged; the run is stopped/flagged if it is not `deepseek-flash`, so all labels come from
one model. Date: 2026-12-09.

**D-067 — Full pass approved for four filters.**
Toxic (50,000), Jigsaw threat (159,571), DBpedia film and organism (150,000 each). No other
filters are labeled. Date: 2026-12-09.

**D-068 — J6 DeepSeek budget is $25.00 and the project cap rises to $55.**
The full pass runs in one go at concurrency 32 with a running budget guard and stops at the
ceiling. It may start in off-peak but never pauses for the price window; if the window
closes, it continues at peak prices. Date: 2026-12-09.

**D-069 — One toxic prompt-B ablation on the 2,250 pilot rows.**
Prompt B applies the Civil Comments rule: a comment is positive if at least half of
independent readers rate it very toxic or toxic. The exact wording is Boqing's round-1
prompt B (`docs/project-6-reports-.../reports/toxic-prompt-ab.md`). It uses a separate
`j5_toxic_b_v1` cache key and never replaces the main v1 labels. Date: 2026-12-09.

**D-070 — J5 answers carried into J6.**
Keep the N ≥ 250,000 cut; S2 stays out of the certification figure; the DBpedia test split
stays in the pool because nothing is tuned on it. Date: 2026-12-09.

**D-071 — J6 replay scores outputs against both DeepSeek and gold.**
The strategy sees only DeepSeek labels through its Oracle; the evaluator always reads gold.
Each output is scored against DeepSeek (what the method believes) and gold (what it actually
achieved). S2/S3 use the same J3/J4 tables and seeds; S4 uses checkpoint 1,000; S5b uses
DeepSeek to verify Jev's yeses. Date: 2026-12-09.

## Stage J7

**D-072 — J7 part B (the TAR baseline) is dropped.**
Boqing's report already has heuristic and target TAR, and a second implementation would put two
sets of TAR numbers in one report. Date: 2026-12-10.

**D-073 — Toxic keeps prompt v1 for the main labels; prompt B is appendix only.**
The J6 prompt-B ablation did not improve TPR/FPR and never replaced the main labels. Date: 2026-12-10.

**D-074 — Jev is a second labeler oracle, not a replacement for DeepSeek.**
Every replay is scored twice: against the oracle's labels (what the method believes it achieved)
and against gold (what it achieved). Gold-scored numbers are the headline. Date: 2026-12-10.

**D-075 — No DeepSeek labels for the other six filters; Jev covers all ten.**
The extra DeepSeek pass would cost about $18 off-peak, beyond the remaining budget. The Jev
replay is restricted to the 45 J3/J4 cells because Jev has no labels for the rest of DBpedia-14. Date: 2026-12-10.

**D-076 — S5b is not replayed with Jev as the oracle.**
Jev checking its own yeses returns S5's output. Date: 2026-12-10.

**D-077 — S2's DeepSeek and Jev results stay in the Chung comparison.**
They sit next to the gold oracle's 0.740 and Chung's 0.653. Date: 2026-12-10.

**D-078 — The J6 four-worker run is recorded as a deviation; future concurrency is total.**
J6 ran four workers × C32 (128 calls in flight) against the approved 32. It had no errors or
429s, so there is no rerun. `fill_llm.py` gains a total in-flight limit (default 32) for future
runs. Date: 2026-12-10.

**D-079 — The J6 cost sentence is corrected.**
The full pass was $20.05 against the $20.26 peak-price dry run, not “much cheaper.” Date: 2026-12-10.

**D-080 — The $0.50 aborted-start placeholder stays, marked as an estimate.**
The team will read the DeepSeek usage page and send the real figure; no fabricated invoice row. Date: 2026-12-10.

## Open / pending

- Wildlife LTS shark data: needed for the final benchmark; owner/team to provide.
- The LLM oracle, LLM keys and HF_TOKEN are not needed until the LLM stages.
