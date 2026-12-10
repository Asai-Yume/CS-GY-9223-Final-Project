# Project 6 work plan: who runs what

Dec 9, 2026 · @Kai

## The split at a glance

Kai runs our pipeline and the DeepSeek labeling. Boqing brings his routing method into our framework, improves our methods and runs the Chung reproduction. The tracks meet at the replay with DeepSeek labels, then the break-even map and the paper.

&#91;embedded content: work plan · 2 tracks of stages, 3 joint steps\]

The replay waits on Kai's DeepSeek labels and Boqing's routing code, and the paper waits on both tracks. The highlighted box is the main paid step; Boqing's Banking77 labels add about $1.60.

## Kai: our pipeline and the DeepSeek labels

Kai runs everything that needs our codebase and the GPU, plus the DeepSeek labeling, in this order:

1. **J4c.** Fixes the four reporting errors in reports/J4.md.
2. **DeepSeek labeler and pilot (J5, part A).** A labeling script in our repo on the same pattern as the Jev one, a dry run, and a pilot of about 9,000 calls (about $0.22) that measures DeepSeek against human labels and against Jev. The full pass waits for approval.
3. **Matches per table (J5, part B).** S2 to S4 at fixed prevalence on DBpedia tables of 10,000 to 500,000 rows, with the full DBpedia-14 embedded. Prediction: at 0.1%, a 500,000-row table brings the minimum audit down to about 5% of the table, and the proxy starts paying off. Free.
4. **DeepSeek full pass.** Toxic, Jigsaw threat, DBpedia film and organism: about 510,000 calls, roughly $13.
5. **TAR baseline.** Stopping rules on S4's loop, which is already continuous active learning: one with no guarantee, and a certified one from our references \[10\] and \[11\] (the target method or QBCB). Prediction: certifying costs about 29 ÷ prevalence labels. Free.
6. **Controlled benchmark.** Filters built from 1, 3, 5 or 7 DBpedia classes, close together or far apart in embedding space, at 0.1 to 20% prevalence, plus H1's head-to-head. Free.

## Boqing: routing, better methods and the Chung reproduction

Boqing brings his routing design into our framework, improves our methods, and runs the reproduction and the toxic label analysis:

1. **Close out round 1.** The raw files behind his headline tables, a DeepSeek cost ledger, and his settings recorded in DECISIONS.md. Free.
2. **Routing as strategy S6.** His design in our harness, on a branch with tests: the proxy flags candidates at a low cutoff, the oracle checks them, and an audit checks the rest. It runs first with human labels, then with DeepSeek labels. Free.
3. **Better methods.** A hybrid S4 (discovery finds matches, a random share of labels trains the proxy) and a leaner certificate (one audit pool for the rejected rows, one combined bound), measured as labels needed to reach 90% recall. Free.
4. **Second Chung reproduction.** Banking77 filtered one intent at a time (about 1.3% prevalence), labeled with DeepSeek through our labeling script: about 65,000 calls, roughly $1.60. Compare macro F1 with Chung's Table 5, alongside toxic.
5. **Toxic label analysis.** Using the Civil Comments vote shares, measure how much of toxic's difficulty comes from borderline comments, for human, Jev and DeepSeek labels. Free.

## Together

Three steps need both tracks:

1. **Replay with DeepSeek labels.** Kai's pipeline reruns S2 to S6 and the TAR baseline with DeepSeek as the oracle, scored against human labels, with Jev's cached answers as a cheap third labeler. The same saved labels replay three cascade orders at no extra cost: Jev then DeepSeek, proxy then DeepSeek, and proxy then Jev then DeepSeek.
2. **Break-even map.** For each setting, the cheapest strategy that meets the target, in labels and dollars (embedding and compute included), plotted against matches per table.
3. **Paper.** Kai writes the controlled study: setup, H1 to H3, TAR, the minimum audit cost and matches per table. Boqing writes the methods and the real-LLM study: routing, better methods, labeler quality and the Chung reproductions. The introduction, related work and the break-even map are joint.

## Paid experiments: what to label and what it costs

DeepSeek only for now. Labeling every planned row costs about $14, taking total spend from about $27 to about $42, just over the $40 cap; a $45 cap leaves room for retries. These are rough numbers from rates already seen; the J5 dry run gives the real ones before the full pass.

| Rows | Count | Labeled by | Rough cost |
| --- | --- | --- | --- |
| Toxic Conversations, natural prevalence | 50,000 | Kai | $1.25 |
| Jigsaw threat, all comments | 159,571 | Kai | $3.99 |
| DBpedia film, 150,000-row pool | 150,000 | Kai | $3.75 |
| DBpedia organism, 150,000-row pool | 150,000 | Kai | $3.75 |
| Banking77, 5 single-intent filters | 65,415 | Boqing | $1.63 |
| **Total** | **574,986** |  | **$14.36** |

The rows cover Chung's dataset (toxic), a rare fuzzy filter (threat), a clear-cut filter (film), a filter whose wording and labels disagree (organism), and Chung's own benchmark filtered per intent (Banking77). The rate is DeepSeek's from Boqing's runs: about ¥0.18 per 1,000 rows, at 7.2 ¥ per $. Toxic gets fresh labels with our filter wording, so every label in our cache uses the same prompt. A second labeler (Gemini 2.5 Flash at about $14, or a free open model on Kai's RTX 4090) waits for the DeepSeek results.

## How we work in parallel

One repo, one set of frozen settings, one cost ledger and one label format keep the two tracks comparable.

- **One repo.** Kai's repo moves to a private GitHub repository with Boqing as a collaborator. Each of us works on a branch and merges by pull request. Nobody commits .env.
- **Frozen settings.** Filter wording (AGENTS.md §4), R\* = 0.90, δ = 0.05, table seeds and human labels as the quality reference stay fixed. Any change goes in DECISIONS.md first. Kai numbers new decisions from D-059, Boqing from D-200, so they never clash.
- **One cost ledger.** reports/cost\_ledger.csv gains a column for who ran each job. Every paid job starts with a dry-run estimate that both of us see.
- **One labeling script.** Both of us run DeepSeek through src/needle/fill\_llm.py (built in J5), with the same model version and prompt, into the label-cache schema of AGENTS.md §5. Each of us keeps our own key in our own .env.
- **Data handoff.** Boqing gets data/processed/, the embeddings and the cached Jev labels from a shared drive, not git, so his row ids match ours.
- **Reviews.** Each stage ends with reports/\<stage>.md, which goes to Claude for review as before.

## Decisions to make before starting

- [ ] **Cap:** raise it from $40 to $45 for the DeepSeek pass (estimate about $14; the J5 dry run confirms).
- [ ] **Second labeler,** once the DeepSeek results are in: Gemini 2.5 Flash (about $14 more) or a free open model on Kai's GPU.
- [ ] **Deadline:** the date both tracks stop running experiments and switch to writing.
- [ ] **Paper type:** a break-even analysis or a method paper. It sets whether Kai's controlled benchmark or Boqing's better methods come first.

## Getting started

1. **Kai:** push the repo to a private GitHub repository and add Boqing as a collaborator. First check that .gitignore covers .env, data/, cache/ and models/, and that no key appears anywhere in the git history.
2. **Kai:** share data/processed/, cache/embeddings/ and the Jev label cache through a shared drive, and save this plan in the repo as docs/work-plan.md.
3. **Kai:** run J4c, then J5 (the DeepSeek pilot and the matches-per-table test).
4. **Boqing:** add his own DeepSeek key to his own .env, then give his agent the prompt below.

Boqing's first prompt (stage B1, free):

```
Read AGENTS.md, DECISIONS.md, LOG.md, docs/work-plan.md, docs/agent-stage-log.md and reports/J1.md to J4.md before doing anything.

STAGE B1 — close out round 1 and plan the routing port. Work on the branch boqing/b1. NO paid API calls in this stage.

1. Round-1 evidence. Put the raw files behind the headline tables in docs/project-6-reports-2026-12-10/ into docs/boqing-round1/: per-run results (CSV or JSON), DeepSeek labels with row ids, prompts A and B verbatim, the code and seeds that built the 10k and 50k tables, and the source of the Civil Comments vote shares. Fix docs/experiment-evidence-index.md so every link resolves. Never include keys or .env.
2. Cost ledger. Add each round-1 DeepSeek job to reports/cost_ledger.csv: who = boqing, model, calls, input and output tokens, ¥, and $ at the exchange rate on the bill. Flag retries and anything that doesn't reconcile.
3. Decisions. Record the round-1 settings in DECISIONS.md, numbered from D-200: labeler and mode, embedding model, LR settings (C = 10), routing cutoff 0.030, the two-stratum 90/90 audit and its δ split, prompt B, table sizes, and the toxic de-duplication (49,880 rows).
4. Routing port plan. Describe how routing becomes strategy S6 in our harness: inputs (embeddings, the Oracle), training sample, cutoff, which rows go to the oracle, which audit it uses (yours, AGENTS.md §7, or both as options), and what it records so its results line up with S2 to S5b. List the tests you will add, at least: it never reads gold except through the Oracle; a row checked twice is charged once. Add a code skeleton only.

Commit, open a pull request, and write reports/B1.md with: 1. what I did; 2. files added; 3. ledger totals in ¥ and $; 4. decisions recorded; 5. the S6 plan; 6. open questions. Print it in full as your final message and stop.
```
