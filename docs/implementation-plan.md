<!-- Background and rationale. Where this file and AGENT_BRIEF.md disagree, AGENT_BRIEF.md wins. -->

# Project 6 implementation plan (updated Dec 2, 2026)

Professor's feedback:
- Add a Jev API baseline: TypeSafe's decision model, asked yes/no on every row.
- Read Chung et al. (the Google paper) more deeply.

Together, these make Chung's pipeline the backbone of the project and a zero-training yes/no model the outside comparison. TAR becomes optional.

## 1. Chung et al. (v6): what matters

Pipeline and defaults to copy:
- Gecko text-embedding-005 (768-d) embeddings.
- Random sample of 200 rows (Table 2) or 1,000 rows (FEVER, Table 10).
- Labels from Gemini 2.5 Flash.
- sklearn LogisticRegression with defaults plus class_weight='balanced'.
- SMOTE when there are about 100 or fewer minority examples; downsampling at an imbalance ratio of 50 or more.
- No tuning (Table 13).

The fallback check is in-sample:
- Sec 4.3 evaluates the proxy "on the training sample" against LLM labels.
- Sec 4.4 keeps the proxy if it is within an absolute 10% drop.
- Read as written, the proxy must agree with the LLM on at least 90% of its own training sample.
- A proxy that answers "no" to every row passes whenever prevalence is below 10%.
- There is no held-out set and no confidence bound.

Correction to the proposal's background:
- Table 3's "imbalance ratio" is the largest category divided by the smallest: BBC 511/386 = 1.32, Emotion 5362/572 = 9.37.
- Per-intent Banking77 queries are about 1.3% positive, and the proxy still matched the LLM (macro F1 0.700 vs 0.707).
- So prevalence alone doesn't predict failure; separability matters too (supports H1).

Metrics:
- Results are macro F1 against gold labels. For binary datasets this averages in the majority class's F1.
- "Relative accuracy" = proxy macro F1 / LLM macro F1.
- We report positive-class precision and recall instead.

Sampling (Sec 5.4, Fig 4, Table 10):
- Random sampling is the default.
- "AL (stratified)" always samples rows the current proxy thinks are minority-class. It balances the Toxic Conversations sample within about 150 labels.
- On SciFact (about 1 relevant document per 5K), every method's sample is almost all negatives.
- The 51,639x figure is serialized latency. A batched retrain-and-score loop on precomputed embeddings should take milliseconds per round (our estimate).

Imbalanced training (Fig 5):
- Ratios of 1-150 are simulated with labels already in hand.
- On Toxic Conversation, F1 falls from about 0.78 to about 0.55 with weighted loss, or about 0.70 with downsampling, at 150:1.
- This covers training only; finding positives and checking quality are what we add.

Costs (Table 6):
- 728x cheaper with precomputed embeddings, but only 2.5x when embeddings are computed per query (embedding costs about a third of LLM inference).
- The cost model must state whether embedding the table is charged per query or amortized.
- A proxy that fails costs only sampling + training, because its labels are reused.

Embeddings (Fig 6):
- The open EmbeddingGemma-300m is consistently worst; Gecko ≈ Gemini.
- The separability score (inter-class distance / intra-class variance) only annotates PCA plots (Fig 7).

Open problems the paper names:
- Sec 5.3: rare relevant documents make sampling and training "near impossible".
- Sec 6.2: rare classes in AI.CLASSIFY (DBpedia needs 4,000-8,000 samples, Table 15) and low-selectivity semantic joins.

## 2. Jev yes/no baseline

What Jev is:
- TypeSafe AI's "System One" decision model. It returns typed answers, not text.
- A Noul (yes/no) question returns `noul`, the probability the condition is true. There is no separate confidence field for Noul answers.
- Price: $0.042 per million input tokens; output is free. New accounts get $5 of free credit.
- TypeSafe reports 70-500 ms latency and a 32K-token context.

Setup:
- `pip install typesafe-sdk` (Python 3.10+); key in `TYPESAFE_API_KEY`.
- Use `AsyncTypeSafeClient` for concurrency.
- The examples send one text per request, with several questions allowed per request.
- Pin `jev-1.13.0`, not `jev-latest`, and log `response.model`.

Baseline definition:
- Send one Noul question per row, worded the same way as the LLM predicate.
- Accept the row if noul >= 0.5. No labels and no training.
- Cache every noul value. A threshold sweep (0.3 / 0.5 / 0.7) is then free.
- Label any threshold chosen using gold labels as an upper bound.

Expected behaviour:
- Recall shouldn't depend on prevalence, since nothing is sampled.
- Precision should fall with prevalence: a 1% false-yes rate gives about 9% precision at 0.1% prevalence.
- That is the opposite failure from the proxy, whose recall collapses because the sample misses positives.

Cost and latency:
- Every row costs a call, so cost grows with table size.
- Jigsaw is about 160 tokens per row, roughly 25M tokens, or about $1 per predicate.
- A full pass is about 160K calls, so concurrency and rate limits matter. The proxy scores the whole table in under a second once embeddings exist.

Prior evidence:
- A Banking77 test found Noul answers underconfident on true cases: mean P(true) was 0.84, and only 56% cleared 0.9.
- JEVDB-Flash (Purdue, arXiv:2610.02046) runs jev-1.13.0 at a fixed 0.5 threshold:
  - best or tied on 14 of 21 SemBench queries;
  - uneven elsewhere: F1 0.24-0.30 on one Shelob join query.
- Run-to-run variation exists (one example ranged 0.43-0.53 over 15 runs). Re-run a 1K-row subset twice and report the flip rate.

Optional extension: send only Jev's yeses to the LLM. This cheaply fixes precision at low prevalence; recall stays Jev's.

## 3. Architecture: one replay harness

Precompute per table:
- embeddings (once);
- gold labels;
- LLM labels per (row, predicate), cached;
- Jev noul values per (row, predicate), cached.

Every strategy buys labels through a meter that counts LLM calls, tokens, dollars and latency. The meter splits cost into discovery, training, certification, verification and fallback.

Output: accepted row ids, scored against gold (positive-class precision and recall) and against LLM labels separately. Many seeds per setting cost nothing extra.

Strategies, each step isolating one change:
1. LLM on every row (quality reference, cost ceiling).
2. Chung proxy: random sample + in-sample 90% rule (reproduction).
3. Chung proxy + held-out recall check (isolates certification).
4. Discovery-sampled proxy + held-out recall check (our method; isolates discovery).
5. Jev yes/no on every row, threshold 0.5 (professor's baseline; zero training).
6. Optional: Jev yeses verified by the LLM; TAR-lite.

## 4. Build order (two people can run tracks A and B in parallel)

Track B, days 1-3:
- Get the data.
- Compute embeddings (EmbeddingGemma-300m, or a stronger open model as a sensitivity check).
- Run the Jev pass over every row and predicate (cached).
- Run LLM labels for every row (cheap model, batch API, cached).
- Measure Jev and LLM precision and recall against gold.

Track A:
1. Days 1-2: harness + Chung baseline with gold labels as a perfect oracle ($0).
   - Jigsaw threat / identity_hate / severe_toxic.
   - Prevalence sweep at a fixed table size; samples of 200 and 1,000; 100 seeds.
   - (AGENT_BRIEF.md moves the 5%+ cells to DBpedia, because Jigsaw threat has only 478 positives.)
2. Day 3: swap in cached LLM labels and rerun.
3. Days 3-5: discovery sampler.
   - Retrain the logistic regression between batches of about 50 labels.
   - Take mostly top-scored rows plus 10-20% random.
   - Optional cluster bandit with reward = positives found.
   - Track positives found per LLM call.
4. Days 5-6: held-out recall check.
   - Draw a fresh sample stratified by proxy score.
   - Compute weighted recall and precision with a 95% lower bound.
   - Accept or fall back; compare the decisions with Chung's rule.

Then together:

5. Plug in the Jev baseline (and the optional variants).
6. Cost model (calls / tokens / $ / latency; embedding charged vs amortized), break-even plots, write-up.
