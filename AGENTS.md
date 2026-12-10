# Agent brief: when do proxy models pay off for rare semantic filters?

Course project for CS-GY 9223 Data Engineering (NYU, Fall 2026).
Team: Kai Kang (ck4193), Boqing Xin (bx2229). They review every milestone.

How to use this file:
- For Claude Code, rename it to `CLAUDE.md`. For other coding agents, rename it to `AGENTS.md`.
- Keep the `docs/` folder next to it.
- Where this brief and `docs/implementation-plan.md` disagree, this brief wins.

---

## 0. Fill in before the agent starts

The agent must stop and ask if any of these is blank or unclear.

| Item | Value | Notes |
|---|---|---|
| Final deadline | 12/11/2026 | The agent drops "Could" items first if time is short. |
| Mid-check date | 12/09/2026 | |
| Where the agent runs | PC | Laptop / NYU HPC / Colab. It needs internet access to PyPI, Hugging Face, Kaggle, api.typesafe.ai and the LLM provider. A GPU is recommended for embeddings. |
| Total API spending cap | $55 | Suggested: $75. Hard limit. Raised from $40 on 2026-12-09 (D-068). |
| Approval threshold per paid job | $10 | Suggested: $10. Above this, show a dry-run estimate and wait. |
| LLM labeler ("oracle") | ____ | Default: Gemini 2.5 Flash if still offered, to match Chung et al.; otherwise a current low-cost model with structured output. Non-reasoning mode, temperature 0. |
| LLM prices (USD per 1M tokens, in/out) | ____ | Record the source page and date in `configs/models.yaml`. |
| Jev model | `jev-1.13.0` | Pin it. Log `response.model`. |
| Embedding model | `google/embeddinggemma-300m` | Gated on Hugging Face: accept the license first. |
| Keys in `.env` | `TYPESAFE_API_KEY`, LLM key (e.g. `GEMINI_API_KEY` or `OPENAI_API_KEY`), `HF_TOKEN` | Never commit `.env`. |
| Kaggle | `~/.kaggle/kaggle.json` | The Jigsaw competition rules must be accepted on kaggle.com, or put `train.csv` in `data/raw/jigsaw/` yourself. |
| Wildlife ads data (LTS) | yes / no, path ____ | Linked from github.com/VIDA-NYU/LTS. This is the handout's "nuanced predicate" dataset. |
| Code repo | URL ____ | Private during the course? Public at the end? |
| Course AI-use policy | ____ | `LOG.md` and `DECISIONS.md` double as the disclosure record. |

---

## 1. Goal

Chung et al. (SIGMOD 2026) speed up LLM filters such as `WHERE AI.IF('...', text)`:
- an LLM labels a random sample of rows;
- a logistic regression (the proxy) is trained on embeddings of those rows;
- the proxy labels the rest of the table, with a fallback to the LLM.

This works when matching rows are common. We study rare predicates (0.1-10% of rows match) and ask when the proxy still pays off once every cost is counted:
- finding positives,
- training,
- checking quality (certification),
- verifying,
- falling back.

We compare against calling the LLM on every row, and against Jev (a cheap yes/no decision model) on every row.

Hypotheses (from `docs/proposal.pdf`):
- **H1.** A random-sample proxy's recall is better predicted by labeled positives per positive subtype, and by separability, than by prevalence alone. Signals measurable from the labeled sample predict failure.
- **H2.** At 1% prevalence or below, a sampler that hunts for positives reaches the same proxy quality as random sampling with substantially fewer LLM labels. The advantage shrinks as prevalence rises.
- **H3.** Below some prevalence, the LLM labels needed to certify recall exceed the labels needed for training. There, calling the LLM (or Jev) on every row is cheaper end to end.

Main deliverables:
- A **break-even map**: for each (prevalence × number of positive subtypes) cell, which strategy meets the quality target at the lowest cost, and separately at the lowest latency.
- The failure-signal analysis for H1.

---

## 2. Ground rules (must follow)

1. **Gold labels never enter a strategy.**
   - Strategies see only row ids, embeddings, and an `Oracle` object that returns labels for requested row ids and charges cost.
   - Gold labels are read only by the evaluator.
   - The one exception is "perfect-oracle" runs, where the Oracle serves gold labels. Those runs are tagged `oracle=gold`.
2. **No network calls inside experiments.**
   - Every LLM, Jev and embedding call happens in separate cache-filling scripts.
   - Those scripts are resumable, rate-limited, log tokens, latency and model version, and never re-query a cached key.
   - Experiment code asserts that every key it needs is already cached.
3. **Money.**
   - Before any paid job, print a dry-run estimate (rows × tokens × price).
   - Pilot on 500 rows first.
   - Wait for approval above the per-job threshold. Never exceed the total cap.
   - Use batch APIs when available.
   - Keep a running spend total in `LOG.md`.
4. **Secrets** live only in `.env`, which is gitignored. Never print keys.
5. **Don't change research decisions silently.** This covers predicate wording, prompts, targets, grids, sample sizes and model versions. If something must change, write it in `DECISIONS.md` and ask.
6. **Reproducibility.**
   - Pinned dependencies; seeds for everything; experiment settings in YAML.
   - Every result row records its config hash and git commit.
7. **One milestone at a time** (section 9).
   - End each milestone with `reports/M<k>.md`: what was done, key numbers, figures, open questions, money spent.
   - Then stop and wait for review.
8. **Test core logic before running grids:** the meter, the table builder, and certification coverage.
9. **Prefer simple and correct over clever.** If a step is ambiguous, pick the simplest reading, log it in `DECISIONS.md`, and continue unless it affects money or the research claims.

---

## 3. Repository layout (suggested)

```
.
├── CLAUDE.md / AGENTS.md        # this brief
├── README.md                    # how to reproduce, exact commands
├── DECISIONS.md  LOG.md
├── pyproject.toml / requirements.txt (pinned)
├── .env.example                 # key names only
├── configs/
│   ├── datasets.yaml            # sources, text fields, predicates, gold rules, pools
│   ├── models.yaml              # LLM / Jev / embedding: names, versions, prices (+ source, date)
│   └── experiments/*.yaml       # grids
├── data/{raw,processed}/        # gitignored
├── cache/{embeddings,labels}/   # gitignored
├── src/needle/
│   ├── data.py                  # load + normalize → parquet(row_id, text, gold_<pred>, subtype)
│   ├── tables.py                # make_table(dataset, predicate, p, N, table_seed)
│   ├── embed.py                 # fill embedding cache
│   ├── fill_llm.py  fill_jev.py # fill label caches (resumable, rate-limited, dry-run)
│   ├── oracle.py                # Oracle (gold | llm), Meter
│   ├── proxy.py                 # Chung-style logistic regression
│   ├── samplers.py              # random, discovery (active search), optional cluster bandit
│   ├── certify.py               # stratified audit + bounds (section 7)
│   ├── strategies.py            # S1..S6 (section 6)
│   ├── signals.py               # H1 signals
│   ├── evaluate.py  costmodel.py
│   ├── run.py                   # grid runner → results/*.parquet (joblib parallel)
│   └── plots.py
├── tests/
└── reports/
```

---

## 4. Data, predicates and tables

| ID | Source | Rows | Text field | Predicates (gold rule) | Role |
|---|---|---|---|---|---|
| `toxic` | HF `mteb/toxic_conversations_50k` (check splits; Chung reports 52K rows, imbalance 11.61) | all | `text` | `toxic`: label == 1 | Reproduce Chung (their Table 5, Fig 4a, Fig 5c, Table 10) |
| `jigsaw` | Kaggle `jigsaw-toxic-comment-classification-challenge`, `train.csv` | 159,571 | `comment_text` | `threat`, `identity_hate`, `severe_toxic` (column == 1) | Naturally rare |
| `dbpedia` | HF `fancyzhx/dbpedia_14`, train split | pool of 150,000, stratified by class (seeded) | title + ". " + content | Union-of-classes predicates (below) | Controlled subtype benchmark |
| `wildlife` | LTS shark ads (linked from the LTS repo) | 14,533 | ad text | LTS shark task definition (copy from the LTS paper/repo and record it) | Nuanced predicate; about 500 expert labels |
| `banking77` (Should) | HF `PolyAI/banking77` or `mteb/banking77`, train + test | 13,083 | `text` | Per intent | Second Chung reproduction |

Expected counts (check them in M0):
- Jigsaw positives: threat 478, identity_hate 1,405, severe_toxic 1,595.
- DBpedia-14 train: 40,000 per class.

**Predicate wording (defaults; confirm or edit).** The LLM prompt, Jev's question and the discovery sampler's seed embedding all use exactly this text.

| Predicate id | Text | Gold classes (k) |
|---|---|---|
| `toxic.toxic` | The conversation is toxic. | — |
| `jigsaw.threat` | The comment threatens violence or harm against a person or group. | — |
| `jigsaw.identity_hate` | The comment attacks or demeans people because of their identity, such as race, religion, ethnicity, gender, or sexual orientation. | — |
| `jigsaw.severe_toxic` | The comment is severely toxic: extremely hateful, aggressive, or abusive. | — |
| `dbpedia.film` | The article is about a film. | Film (1) |
| `dbpedia.plant` | The article is about a plant. | Plant (1) |
| `dbpedia.organism` | The article is about a living organism. | Animal, Plant (2) |
| `dbpedia.organization` | The article is about an organization. | Company, EducationalInstitution (2) |
| `dbpedia.person` | The article is about a person. | Artist, Athlete, OfficeHolder (3) |
| `dbpedia.place` | The article is about a place. | Building, NaturalPlace, Village (3) |

Read the DBpedia class ids from the dataset's features; don't hard-code them.

**Table builder.** `make_table(dataset, predicate, p, N, table_seed)`:
- Draws round(p·N) positives uniformly from the pool's positives. For k > 1 this keeps the natural mix; record per-subtype counts.
- Draws the rest of the N rows from the pool's negatives.
- If a cell is infeasible (not enough positives), skip it and log why.

**Grids (defaults):**
- `jigsaw`: N = 100,000; p ∈ {0.1, 0.25, 0.5, 1.0}% where feasible. Threat stops at 0.25%.
- `dbpedia`: N = 100,000 drawn from the 150K pool; p ∈ {0.1, 0.5, 1, 5, 10}%.
- `toxic`: the full table at natural prevalence (reproduction).
- `wildlife`: the full shark table at natural prevalence. Quality is measured only on the expert-labeled subset.
- Seeds: 5 table seeds per cell × 20 run seeds per table. Use 5 × 4 for S4 if runtime exceeds 2 hours.
- Use the same run seed across S2 and S3 so they share the training sample (paired comparison).

Truncate every text to 2,000 characters for all models, and record this.

---

## 5. Oracles and caches

**Label cache schema** (parquet or SQLite), one row per (dataset, predicate_id, row_id, source, model, prompt_id):
- `value`: LLM 0/1/NA; Jev float `noul`
- `status`: `ok` | `refused` | `parse_error` | `error`
- `tokens_in`, `tokens_out`, `latency_ms`, `timestamp`, `run` (default 1)

**LLM labeler.** Temperature 0. Constrain the answer to yes/no with structured output. Prompt (versioned as `prompt_id = v1`):

```
You label rows for a database filter.
Condition: {predicate_text}
Text: """{text}"""
Does the text satisfy the condition? Answer yes or no.
```

- Safety blocks and refusals become `status=refused`. **Never map them to "no".** Report the rate per predicate.
- Jigsaw contains slurs and threats. If the provider lets you relax safety filters for classification, do so and record it.
- Banking77 (Should tier): label with one 77-way classification call per row, as in Chung's Table 3 prompt, and derive the per-intent binary labels. That is 13K calls instead of 1M. Log this in `DECISIONS.md`.

**Jev.**
- `pip install typesafe-sdk`; `AsyncTypeSafeClient` with a concurrency limit (start at 16) and exponential backoff.
- One yes/no ("Noul") question per row, with `instructions = predicate_text`.
- Store `answers["match"].noul`, the probability of yes.
- The call shape below comes from the SDK docs and is untested. Verify it:

  ```python
  r = await client.system_one(state=text, questions={"match": Noul(instructions=predicate_text)})
  p_yes = r.answers["match"].noul   # also log r.model
  ```

- Stability check: re-query 1,000 random rows per predicate under `run=2`. Report how often the answer flips at the 0.5 threshold.

**Embeddings.**
- `google/embeddinggemma-300m` via sentence-transformers, 768 dimensions, L2-normalized.
- Store as float16 `.npy`, aligned with a row_id index. Embed each pool once.
- Record the prompt or task prefix used (from the model card), and the throughput (rows/s) for the latency model.

**Rough call volume for planning** (the agent's dry-run replaces these):
- LLM: toxic ~50K + jigsaw ~479K (3 predicates) + dbpedia ~900K (6 predicates × 150K) + wildlife ~15K ≈ 1.45M calls.
- At ~170 input tokens per call that is ≈ 250M input tokens.
- Cost = tokens × price. That is about $25 at $0.10 per 1M input tokens.
- Jev is about $10 at $0.042 per 1M, more than the $5 sign-up credit.
- To save money: fewer DBpedia predicates, a smaller pool, or one 14-way DBpedia classification call per row. Log the choice.

---

## 6. Strategies

Every strategy returns the accepted row ids plus a cost breakdown.

Common rules:
- Proxy = `LogisticRegression(class_weight="balanced", max_iter=1000)`, with all other settings at sklearn defaults. Positive if P ≥ 0.5.
- A label bought once is reused within the run, never charged twice.
- Rows whose label is already known are output using that label.

- **S1 LLM-all.** Buy oracle labels for all N rows. Output = rows labeled 1.
- **S2 Chung (reproduction).**
  1. Draw a uniform sample of n ∈ {200, 1000} and buy its labels.
  2. If the sample has only one class, fall back.
  3. Otherwise train the proxy and compute its *in-sample* accuracy against the sample's oracle labels.
  4. Accept if accuracy ≥ 0.90 (τ = 0.10).
  5. Accepted: output = sample positives plus proxy positives on the remaining rows.
  6. Fallback: buy oracle labels for all remaining rows; output = oracle positives.
  - Ablation (Should): SMOTE when minority ≤ 100 (imbalanced-learn, `k_neighbors = min(5, minority−1)`), or downsample the majority to 1:1 when the ratio ≥ 50. The paper doesn't pin exact rules; log the choice.
- **S3 Chung + certification.** Same training sample as S2 (same run seed). Replace the in-sample rule with the certification in section 7.
- **S4 Discovery + certification.** Spend the label budget B in batches of 50, with checkpoints at B = 200, 500 and 1000 along one trajectory:
  1. Batch 1: the 25 rows most similar (cosine) to the predicate-text embedding, plus 25 uniform random rows.
  2. Each later batch: if the labels so far contain both classes, train the proxy and take 85% top-scored unlabeled rows plus 15% uniform random. Otherwise keep taking the next most-similar rows.
  3. At each checkpoint, train the final proxy on all labels, then run section 7.
  - Certification at a checkpoint works on a copy of the run state. Its audit labels are never fed back into the discovery trajectory, so each checkpoint matches a run with that budget.
  - Cost at checkpoint B = B discovery labels + that checkpoint's audit (+ fallback if any).
  - Optional **S4b cluster bandit:** k-means (k = 50) on embeddings, Thompson sampling over clusters with Beta(1 + positives, 1 + negatives), top proxy scores within the chosen cluster.
- **S5 Jev yes/no (professor's baseline).**
  - Output = rows with cached `noul ≥ 0.5`. Cost = N Jev calls. No LLM.
  - Analysis only: thresholds 0.3 and 0.7. Any threshold tuned on gold labels is reported as an upper bound.
- **Optional:**
  - **S5b:** Jev, plus the LLM verifies Jev's yeses.
  - **S6 TAR-lite:** the S4 loop, but output = all rows the oracle labeled positive. Stop after 2 consecutive batches with no new positives, or at the budget.
  - **`verify_accepted` flag for S3/S4:** the oracle labels every row the proxy accepted (charged as verification), and the output keeps only the verified positives.

---

## 7. Certification

Certification is measured against oracle labels. Default target: recall R* = 0.90 with 95% confidence (δ = 0.05). Confirm both.

Notation:
- L = rows labeled before certification, with K known positives among them.
- U = all other rows. s = final proxy scores on U.

Procedure:
1. **Strata.**
   - A = {s ≥ 0.5} (accepted).
   - Sort the rejected rows by s, descending, and split them into R1 = top 1%, R2 = next 4%, R3 = next 15%, R4 = the remaining 80%. Each stratum has at least 1 row.
2. **Audit budgets.** B_a ∈ {500, 1000, 2000, 5000, 10000, 20000, 50000}. Evaluate each independently from a fresh draw; no sequential peeking.
   - The large budgets matter at 0.1% prevalence. An audit of 1,000 rows that finds no positives in an 80K-row stratum still allows about 360 hidden positives (at δ/5). F3 needs the point where certification first succeeds.
   - Labels are cached, so large budgets cost nothing extra to simulate. The cost model still charges them.
   - Allocation: min(N_h, 20) rows per stratum first.
   - Distribute the rest in proportion to N_h·sqrt(m_h(1−m_h)), where m_h = mean proxy score in stratum h, clipped to [0.001, 0.999].
   - Cap each stratum at N_h and redistribute any overflow.
3. **Audit.** Sample uniformly without replacement within each stratum. Buy the labels (charged as certification). x_h = positives found among the n_h audited rows.
4. **Bounds.** One-sided Clopper–Pearson per stratum at level δ/5 (Bonferroni over 5 strata):
   - lo_h = BetaInv(δ/5; x_h, n_h − x_h + 1), or 0 if x_h = 0.
   - hi_h = BetaInv(1 − δ/5; x_h + 1, n_h − x_h), or 1 if x_h = n_h.
   - a_LB = x_A + (N_A − n_A)·lo_A (positives in the accepted stratum).
   - r = Σ_{h∈R} x_h (audited positives in rejected strata; known, so they go to the output).
   - b_UB = Σ_{h∈R} (N_h − n_h)·hi_h (positives still hidden in the rejected strata).
   - Recall_LB = (K + a_LB + r) / (K + a_LB + r + b_UB).
5. **Decision.**
   - Accept if Recall_LB ≥ R*. Output = L positives ∪ (A minus audited negatives) ∪ audited positives found in rejected strata.
   - Otherwise fall back: buy oracle labels for all still-unlabeled rows; output = oracle positives.
6. **Coverage test (required before use).**
   - Build synthetic tables (N = 100K; p ∈ {0.1, 1, 10}%) with proxy scores drawn from class-conditional Beta distributions.
   - Check that Recall_LB ≤ true recall in at least 95% of 1,000 trials.
   - Binomial bounds are conservative for sampling without replacement; that's acceptable.

Per run, record: Recall_LB, the decision, the true recall against the oracle and against gold, and labels by phase.

Also report Chung's rule (S2) against the truth (oracle recall ≥ R*): its false-accept and false-reject rates, next to the same rates for certification (S3).

---

## 8. Metrics, signals, cost and latency

**Quality, positive class only (never macro F1).** Precision, recall and F1 of the output, computed separately against gold and against the oracle.
- "Meets target" for the break-even map = recall against the oracle ≥ R* in at least 90% of runs. In `oracle=gold` runs, the oracle is gold.
- Gold-based quality is reported alongside.

**H1 signals** (computed from the labeled sample only, for S2 runs):
- `n_pos` and `n_pos/n`;
- cross-validated AUC of the proxy on the sample (5-fold stratified; NaN if n_pos < 5);
- mean pairwise cosine similarity among positives;
- kNN purity of positives (share of each positive's 10 nearest labeled neighbors that are positive).

Fit a logistic model predicting failure (true recall vs oracle < R*). Evaluate it with leave-one-predicate-out cross-validation and compare its AUC with a prevalence-only model.

Also compute Chung's separability score on gold per cell, to describe the benchmark: mean distance between class centroids divided by mean within-class variance. Record the exact formula.

**Cost** (`configs/models.yaml` holds prices, sources and dates):
- dollars = LLM tokens in/out × price + Jev input tokens × price + embedding cost.
- Embedding cost is reported both ways:
  - **amortized**: 0 per query;
  - **per-query**: N rows × tokens × an embedding price, or measured GPU-time × $/hour. Log which.
- Break each total down by phase: discovery, training, certification, verification, fallback.

**Latency (simulated).** For each phase: ceil(calls / C) × median per-call latency measured while filling the caches (C = 32 by default), plus measured local compute (training and scoring). Add embedding time when embeddings are charged per query.

**Results schema** (`results/*.parquet`, one row per run):
- **Setup:** dataset, predicate_id, k, p, N, table_seed, run_seed, strategy, params, oracle, config_hash, git_commit.
- **Decision:** accepted, fell_back, recall_LB.
- **Labels by phase:** labels_discovery, labels_certification, labels_verification, labels_fallback.
- **Calls and tokens:** llm_calls, llm_tokens_in, llm_tokens_out, jev_calls, jev_tokens.
- **Cost and time:** dollars_total (+ per phase), latency_s, compute_s.
- **Quality:** precision_gold, recall_gold, f1_gold, precision_oracle, recall_oracle, f1_oracle.
- **Discovery:** positives_in_labeled, subtypes_found (DBpedia, from gold, evaluation only).
- **H1:** the signal columns.

---

## 9. Milestones (stop after each one)

Tiers: Must = M0–M4. Should = M5 (wildlife counts as Must if the data is available: the handout requires a nuanced-predicate dataset). Could = optional strategies.

**M0 Setup and data (no paid calls).**
- Build:
  - repo skeleton, pinned environment, configs;
  - normalized datasets and pools;
  - table builder with tests;
  - embeddings for all pools;
  - a dataset stats table (rows, positives per predicate, mean and 95th-percentile tokens);
  - a **dry-run cost estimate for M2**;
  - `DECISIONS.md`.
- Accept when:
  - tests pass;
  - counts match section 4, or differences are explained;
  - the toxic table's size and imbalance are compared with Chung's 52K rows and 11.61.

**M1 Perfect-oracle results (no paid calls).**
- Build: harness (Oracle, Meter, Evaluator), and S2 with n = 200 and n = 1000 using `oracle=gold` on jigsaw, dbpedia and toxic. Log the H1 signals.
- Deliver: **Fig F1**, plus a table of fallback rate, recall and precision by cell.
- Sanity checks:
  - the S2 proxy should succeed on toxic and on dbpedia at p = 10%, k = 1;
  - S2 should fall back or fail more often as p drops.

**M2 Oracle labels (PAID: needs approval).**
1. Pilot 500 rows per predicate for the LLM and for Jev. Report refusal and parse-error rates, tokens, cost and latency.
2. Get approval.
3. Run the full cache fill (resumable).
- Deliver:
  - LLM and Jev precision and recall against gold per predicate;
  - Jev flip rate;
  - actual spend against the estimate.

**M3 Discovery and certification (no new paid calls).**
- Build:
  - `certify.py`, which must pass the coverage test first;
  - S3 and S4;
  - rerun S2 with `oracle=llm`;
  - S1 and S5 from the caches.
- Deliver:
  - **Figs F2 and F3**;
  - a decision-accuracy table (Chung's rule vs certification).

**M4 Cost model and break-even.**
- Run the full grid for S1–S5.
- Deliver:
  - **Figs F4, F5 and F6**;
  - the H1 predictor analysis;
  - a consolidated `DECISIONS.md`.

**M5 Should / Could.**
- Wildlife at natural prevalence: S1–S5, evaluated on the expert-labeled subset.
- Banking77 reproduction.
- Ablations: SMOTE / downsampling, `verify_accepted`, S4b, S5b, S6.

**M6 Paper assets.**
- Tables as CSV and LaTeX; figures as PDF and PNG.
- A `make reproduce` target that rebuilds everything from the caches.
- A README with exact commands.

---

## 10. Figures

- **F1:** S2 recall (against gold) and fallback rate vs prevalence, for n = 200 and 1000, per dataset.
- **F2:** positives found per oracle call vs label budget: random (S2) vs discovery (S4); also distinct subtypes found (DBpedia).
- **F3:** oracle labels needed to certify R* vs prevalence (S3 and S4), with training labels for comparison (H3).
- **F4:** LLM and Jev precision and recall against gold vs prevalence (shows the base-rate effect).
- **F5:** break-even map. For each cell, the cheapest strategy meeting the target and its cost ratio to the runner-up. Four versions: cost and latency, each with embeddings amortized and charged per query.
- **F6:** stacked cost breakdown by phase, per strategy, for 3 representative cells.

---

## 11. Known pitfalls

- **Provider safety filters** may block toxic Jigsaw text. Treat this as `refused`, never as "no".
- **Gemini 2.5 Flash** may be retired by now. Use whatever model answered, and record it.
- **Logistic regression can't train on a one-class sample.** S2 must handle this by falling back.
- **Raise `max_iter`** if logistic regression warns about convergence.
- **Never estimate recall from discovery labels.** They aren't a uniform sample. Only the audit (section 7) estimates recall.
- **Jev answers vary between runs.** Cache once and treat the cached values as fixed. Report the flip rate.
- **EmbeddingGemma is gated:** HF_TOKEN plus license acceptance.
- **Memory:** store embeddings as float16. The 150K × 768 DBpedia pool is about 230 MB.
- **Long Jigsaw comments:** truncate at 2,000 characters for every model.
- **Speed:** keep runs short by parallelizing over seeds with joblib. Precompute pool-level scores where possible.

---

## 12. Reference material in `docs/`

- `proposal.pdf`: the submitted proposal (hypotheses, datasets, milestones).
- `implementation-plan.md`: rationale, notes on Chung et al. and on Jev.
- `chung-2026-proxy-models.pdf`: Chung et al., arXiv 2603.15970v6.
- `project6-handout.md`: the course handout for this project (requirements: at least 3 datasets, human gold labels, a clear claim).

---

## Kickoff prompt

> Read CLAUDE.md (this brief) and everything in docs/. Then:
> (1) list anything in section 0 that is missing or unclear;
> (2) write DECISIONS.md with the defaults you will use;
> (3) do Milestone M0 only.
> Make no paid API calls. Stop when reports/M0.md is written.

For each later milestone: "Continue with M<k> per the brief. Stop when reports/M<k>.md is written."
