# Project 6 team sync: status, results and files to review

Dec 6, 2026 · @Kai

## TL;DR

Four agent stages are done (J1 to J4b, Dec 5 to 6) for $21.49 of our $40 cap. The main result so far: finding rare matches is cheap, but proving we found them is not.

- **Built:** the Jev yes/no baseline on every row of all three datasets (1.43M calls), local embeddings for 359,571 rows, Chung et al.'s proxy reproduced with human labels standing in for the LLM, a recall certificate (S3) and a discovery sampler (S4).
- **Chung's safety check lets bad proxies through:** it accepted 4,621 of the 4,631 proxies that fell short of 90% recall.
- **Finding vs proving:** on clear-cut DBpedia filters at 0.1 to 0.5% prevalence, discovery found 98% of all matches with 1,000 labels. Yet at 0.1%, a 20,000-label audit certified none of those runs. Our certificate never accepted a bad output.
- **Known errors:** the committed reports/J4.md has four reporting errors, listed below with corrected numbers. The fix (stage J4c) is written but not run.
- **Next decision:** a free stage that tests two method fixes (J5), or the paid LLM-labeling stage, which needs a labeler choice and the project deadline.

## The project and what changed since the proposal

We test when a cheap proxy (logistic regression on text embeddings, trained on LLM labels) can replace an LLM for semantic filters that only 0.1 to 10% of rows match. Every cost counts: finding positives, training, certifying recall, verifying and falling back. The main deliverable is a break-even map: for each prevalence × subtype cell, the cheapest strategy that meets the quality target.

The three hypotheses, as the agent's spec (AGENTS.md) states them:

- **H1.** A random-sample proxy's recall is better predicted by labeled positives per subtype, and by separability, than by prevalence alone; signals measurable from the labeled sample predict failure.
- **H2.** At 1% prevalence or below, a sampler that hunts for positives reaches the same proxy quality as random sampling with substantially fewer labels; the advantage shrinks as prevalence rises.
- **H3.** Below some prevalence, the labels needed to certify recall exceed those needed for training; there, calling the LLM (or Jev) on every row is cheaper end to end.

What changed since the proposal:

- **Professor's feedback (Dec 2):** add the Jev API (TypeSafe's yes/no decision model) as a baseline, and read Chung et al. (Google, SIGMOD'26) more closely. Jev is now strategy S5, and S2 reproduces Chung's method.
- **What the close read of Chung changed:** they label a random sample of 200 or 1,000 rows with Gemini 2.5 Flash and accept the proxy if its in-sample accuracy is at least 0.90. An all-"no" proxy passes that check whenever prevalence is below 10%. They name needle-in-a-haystack filters as an open problem (§5.3, §6.2).
- **Datasets:** Toxic Conversations (Chung's) and Jigsaw stay. DBpedia-14 replaces Banking77 as the controlled benchmark, because Banking77 is too small for the prevalence × subtype grid (it stays optional). BEIR and 20 Newsgroups are out, and so are the LTS wildlife ads (no access).
- **Oracle:** for now, human gold labels stand in for the LLM (a perfect oracle at $0), so the methods are built and debugged before we pay for LLM labels.
- **Targets:** recall of at least 0.90 with 95% confidence (δ = 0.05).

## How the work is run

A coding agent does the work in stages on Kai's desktop (Windows 11, i7-14700KF, 64 GB RAM, RTX 4090), in the repo folder "Final Project/". Each stage runs as a loop:

1. Claude (in our claude.ai project) writes the stage prompt. All prompts are in agent-stage-prompts.md.
2. Kai pastes it to the agent, which does the work, commits, and writes reports/\<stage>.md.
3. Kai pastes the report back; Claude checks the numbers and writes a plain-language review. Reviews and decisions are in agent-stage-log.md.
4. We decide the next step. Decisions go into the next prompt, and the agent records them in DECISIONS.md.

Rules the agent follows (from AGENTS.md):

- Gold labels never enter a strategy; only the evaluator reads them. Runs that use human labels as the oracle are tagged oracle=gold.
- No network calls inside experiments. Jev, LLM and embedding calls go through resumable cache-filling scripts; experiments replay the cache and "pay" for each label they read.
- Money: a dry-run estimate before any paid job. The total cap is $40 and flexible, but any change comes with an estimate first, and the agent never spends beyond an approved amount.
- API keys live only in .env (gitignored); they are never printed or committed.
- Research choices (filter wording, prompts, targets, grids) never change silently: they go in DECISIONS.md and wait for us.

## Experimental setup

Ten filters on three datasets, each tested at several controlled prevalences, with every strategy run on the same tables and seeds.

| Dataset | Rows | Filters | Prevalences tested |
| --- | --- | --- | --- |
| Toxic Conversations (MTEB, Chung's) | 50,000 | toxic ("The conversation is toxic.") | natural 7.93%; 40,000-row tables at 0.1, 0.5, 1, 5% |
| Jigsaw Toxic Comments (Kaggle) | 159,571 | threat, identity\_hate, severe\_toxic | 100,000-row tables at 0.1, 0.25, 0.5, 1% (threat only up to 0.25%) |
| DBpedia-14 | 150,000-row stratified pool | film, plant, organism (animal or plant), organization (company or educational institution), person (artist, athlete or office holder), place (building, natural place or village) | 100,000-row tables at 0.1, 0.5, 1, 5, 10% |

Each cell runs 5 table seeds × 20 run seeds (S4: 5 × 4). Filter wording is fixed as in AGENTS.md §4; other wordings are a later ablation.

| Strategy | What it does |
| --- | --- |
| S1 | Label every row with the oracle |
| S2 | Chung et al.: label a random sample of 200 or 1,000 rows, train class-weighted logistic regression on embeddings, accept if in-sample accuracy ≥ 0.90, else fall back to S1 |
| S3 | S2's sample, but accept only if an audit certifies recall ≥ 0.90 at 95% confidence (stratified audit, Clopper–Pearson bounds); audits of 500 to 50,000 labels |
| S4 | Discovery sampler: batches of 50, first half nearest to the filter text and half random, then 85% top-scored and 15% random; checkpoints at 200, 500 and 1,000 labels, each followed by the S3 audit |
| S5 | Jev on every row; yes if its probability is ≥ 0.5 |
| S5b | Jev on every row, then the oracle checks only Jev's yeses |

Embeddings come from google/embeddinggemma-300m run locally on the GPU: 359,571 rows in 473 s. We measure precision, recall and F1 against human labels; PR-AUC and calibration for Jev; oracle labels used, dollars and latency; and how often each accept-or-fall-back rule decides wrongly (false accepts and false rejects).

## Results so far

All three hypotheses hold up so far, with human labels as the oracle; the LLM-labeled runs are still to come.

| Stage | Date | What it did | Key result | Cost |
| --- | --- | --- | --- | --- |
| J4b | Dec 6 | Fixed J4's decision-accuracy metrics | Chung's check accepted 99.6 to 100% of the proxies that missed 90% recall; certification accepted none. Four reporting errors remain (next section) | $0 |
| J4 | Dec 6 | Certification (S3) and discovery (S4), human labels as oracle | The certificate is valid (coverage 0.999 vs 0.95 required); discovery finds 12 to 55× more matches per label than random sampling; certification rarely passes below about 5% prevalence | $0 |
| J3 | Dec 5 | Embeddings on the GPU; Chung's proxy (S2) with human labels | Chung's check rejected 10 of 9,000 runs, yet 64% of the proxies missed 90% recall. At ≤ 1% prevalence, Jev plus a checker beats the proxy; at ≥ 5% on clear-cut filters, the proxy wins | $0 |
| J2 | Dec 5 | Full Jev pass: 1.43M (row, filter) calls in 53.5 min | Jev's recall stays at 86 to 100% at every prevalence, but its precision collapses as matches get rare (at 0.1%: film 0.50, threat 0.08, organism 0.005) | $21.11 |
| J1 | Dec 5 | Repo setup, data, Jev client, pilot | Data counts match the spec; Jev's median latency is 67 ms; about 3/4 of each call's tokens are fixed overhead | $0.38 |

What the results say about each hypothesis:

- **H1, failure is predictable:** a proxy failed in 100% of runs whose sample held 0 to 2 positives, and in 15% of runs with more than 20. At the same positive count, how tightly the sample's positives cluster (kNN purity) still predicts success (AUC 0.84 to 0.98).
- **H2, finding is cheap:** at 0.1 to 0.5% prevalence on DBpedia, 1,000 discovery labels found 98% of all matches (worst filter 93%); on the fuzzier Jigsaw and toxic filters, 19 to 80%. But a proxy trained on discovery labels generalizes worse at 5 to 10% prevalence (about 0.75 recall vs at least 0.94 from Chung's random sample), so a hybrid is next: discovery to find, a random share to train.
- **H3, proving is not:** in those same DBpedia runs, 238 of 240 outputs met the 90% target, yet a 20,000-label audit certified none at 0.1% and fewer than half at 0.5%.

Our back-of-envelope floor: a certificate that makes no assumptions about where missed matches hide needs at least this many audit labels, however good the output:

```latex
m \ge \frac{R^*}{1-R^*} \cdot \frac{\ln(1/\delta)}{p}
```

With R\* = 0.9 and δ = 0.05, that is about 27,000 labels at 0.1% prevalence, 2,700 at 1% and 540 at 5%. On the cleanest filters our audits needed 2 to 4× the floor. The argument needs checking, including against BARGAIN's result on recall targets with few positives ([arXiv 2509.02896](https://arxiv.org/abs/2509.02896)).

## Known errors in reports/J4.md, with corrected numbers

The committed reports/J4.md has four reporting errors. Stage J4c fixes them but hasn't run yet; until it does, use the numbers below, recomputed from the report's own tables.

| Error | What the report says | Correct reading |
| --- | --- | --- |
| False rejects (sections 4 and 6) | 0% for every method, "by construction" | Our J4b prompt wrongly told the agent that a fallback can never count as a false reject, and every rejection here is a fallback. The real rates are in the chart below. |
| Chung comparison (section 10) | Toxic macro F1 of 0.638 (n = 200) and 0.639 (n = 1,000), below Chung's 0.653 | It averages all five toxic tables, not just the natural one. Its 134 one-class runs at n = 200 match the 132 expected from the 0.1 to 1% tables; the natural table should have none. A rough estimate for the natural table alone is 0.74 at both n. |
| S4 "proxy collapse" (sections 5 and 14) | Proxy-only recall falls as discovery continues, often to 0 | Mostly an artifact: discovery labels the rows the proxy scores highest, so the rows left over are ones it already scored low. Discovery itself found 98% of the matches on DBpedia at 0.1 to 0.5%. |
| H1 AUCs (section 9) | Within-bin AUCs of 0.02 to 0.16 | Printed in the failure direction. In the success direction they are 0.84 to 0.98, as in J4. |

&#91;embedded content: Recomputed from reports/J4.md section 6 as good outputs minus accepted ones (certification accepted no bad output) · S3 with a 1,000-row sample, S4 at checkpoint 1,000; all 45 cells\]

Chung's check has the opposite problem: it turned away almost nothing, and when it said OK, the proxy met the target only 27% (n = 200) or 42% (n = 1,000) of the time.

## Spend

We have spent $21.49, all on Jev, at its list price of $0.042 per million input tokens. That leaves $18.51 under the $40 cap. At the $0.040 rate the TypeSafe dashboard implies, the total is $20.47.

| Dataset | Jev cost (list price) |
| --- | --- |
| Toxic Conversations | $0.72 |
| Jigsaw | $7.46 |
| DBpedia | $13.31 |
| **Total** | **$21.49** |

That covers 511.6M input tokens. Every stage since J2 cost $0. reports/cost\_ledger.csv breaks the spend down by stage, filter and purpose.

## Open decisions

The next stage depends on two answers we don't have yet: which LLM labels the data, and when the project is due.

- [ ] **Run J4c.** It costs nothing and fixes the four reporting errors; the prompt is ready in agent-stage-prompts.md.
- [ ] **Pick the next stage.** J5 is free: it tests a hybrid S4 (discovery finds matches, a random share trains the proxy) and a leaner certificate. The LLM-labeling stage is paid. Proposed: J5 first, unless the deadline is within about two weeks.
- [ ] **Choose the LLM labeler.** Chung's Gemini 2.5 Flash costs about $34 with the batch discount (the cap would rise to about $60); a cheap model costs about $10, within the $18.51 left. The first makes the reproduction cleaner; the second leaves budget.
- [ ] **Confirm the deadline.** It decides whether the LLM stage runs at full scale or on a subset, and when writing starts.
- [ ] **Answer the agent's eight J4 questions.** Proposed answers are in agent-stage-log.md (section "J4b results").
- [ ] **Later:** a filter-wording ablation; a two-annotator audit of gold labels on Jigsaw and toxic; Banking77 (optional).

## Files to share for review

Share the repo without secrets or bulky data, plus three working docs exported from our claude.ai project. Large caches only matter if he wants to re-run experiments.

| What | Where it lives | What it's for | Share? |
| --- | --- | --- | --- |
| AGENTS.md, README.md, DECISIONS.md, LOG.md | repo root | The agent's spec; every decision (D-001 to D-058) with its reason; the run log | Yes |
| src/, tests/, configs/, dependency lock files, .env.example, .gitignore | repo | The code, its 36 tests, the filter wording and prices | Yes |
| reports/: J1.md to J4.md, CSV, JSON and parquet tables, figures/, cost\_ledger.csv | repo | Every result. J4.md still has the four known errors | Yes |
| agent-stage-prompts.md, agent-stage-log.md, implementation-plan.md | claude.ai project; export into docs/, replacing older copies | Every prompt sent to the agent; our review of each report, with corrected numbers; the plan after the professor's feedback | Yes |
| This doc, exported as Markdown | save as docs/SYNC.md | The entry point for him and his agent | Yes |
| project6-proposal.tex, references.bib | claude.ai project | The proposal he co-wrote | Only if he lacks the final version |
| professor-meeting-prep.md | claude.ai project | Related-work notes (SemViews, BARGAIN, SUPG, TAR stopping rules) and the questions prepared for the professor | Optional |
| cache/labels/ | repo, not in git | Jev's labels from the $21 full pass; never re-run it | Only to re-run experiments |
| cache/embeddings/ (about 0.55 GB), data/ | repo, not in git | Inputs to every experiment; both can be regenerated (embeddings take about 8 minutes on a GPU) | Only to re-run experiments |
| models/embeddinggemma-300m | Hugging Face | He downloads it himself: the model is gated, so he accepts its license and uses a Read token | No |
| .env | repo root | API keys (TypeSafe, Hugging Face) | Never |

How to share it:

- Easiest is a private GitHub repo with Boqing as a collaborator. Before pushing, check that .gitignore covers .env, data/, cache/ and models/, and that no key appears anywhere in the git history.
- Large folders go through a shared drive (Google Drive or NYU Box), never git.
- Jigsaw: he can download train.csv into data/raw/jigsaw/ with his own Kaggle account. Toxic Conversations and DBpedia come from Hugging Face.
- If a key was ever pasted or committed anywhere, revoke it and make a new one.

## Review plan and a prompt for his agent

The most useful review is an independent check of the certificate code and of our corrected numbers, because the next stages build on both.

For Boqing:

- Weigh in on the open decisions above, above all the labeler and the next stage.
- Sanity-check the two ideas the results point to: the audit-size floor, and the hybrid of discovery plus a random training share.

For his agent, run on a copy of the repo with this doc saved as docs/SYNC.md and the three project exports in docs/:

```
You are reviewing a research codebase and its reports for a course project on proxy models for rare-match semantic filters. Work read-only.

Read first: docs/SYNC.md, AGENTS.md, DECISIONS.md, LOG.md, docs/agent-stage-log.md, then reports/J1.md to J4.md. reports/J4.md has four known reporting errors (listed in docs/SYNC.md); don't report them again, but do check the corrected numbers.

Rules:
- NO paid API calls (no Jev, no LLM) and no model downloads.
- Don't edit, delete or commit existing files. Write your findings to reviews/<your-name>-review.md.
- Never print, copy or commit API keys; ignore .env.

Review, in order:
1. src/needle/certify.py against AGENTS.md section 7: strata, audit allocation, one-sided Clopper-Pearson bounds at delta/5, the recall lower bound, the accept rule, and the coverage test.
2. The harness: strategies must never read gold labels except through the Oracle; a label bought twice is charged once; costs by phase sum to the total.
3. Recompute from reports/*.csv and reports/*.parquet where the saved tables allow: (a) S3/S4 false-reject rates, where every rejection is a fallback and truth is the output the method would have delivered; (b) S2 macro F1 on the toxic natural-prevalence table only (7.93%, 50,000 rows); (c) S4 discovery recall at checkpoint 1,000. Compare with docs/agent-stage-log.md. Say which numbers you could not check and which file you would need.
4. The audit-size floor in docs/SYNC.md: is the argument right, and is it a valid lower bound for any certificate that makes no assumptions about where missed matches are?
5. Anything else that looks like a bug, a leak of gold labels into a strategy, or a number in the reports that the code or tables don't support.

Run the tests (python -m pytest -q) and report the result. For each finding give: file and line (or table and row), what is wrong, the evidence, and its severity (changes a conclusion / changes a number / cosmetic). End with the list of numbers you verified.
```
