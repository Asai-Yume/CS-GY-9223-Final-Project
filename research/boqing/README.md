# Boqing's Project 6 research results

These experiments measure when a query-specific proxy saves money on semantic filtering. The main comparison includes the cost of training labels, routing, audit, fallback and local compute. It reports human-reference precision and recall for each execution strategy.

[Research overview in Chinese](group_project/research-summary.md) · [Paper draft](group_project/experiments/workplan-paper-draft.md) · [Full experiment results](group_project/experiments/workplan-results.md) · [Toxic routing validation](group_project/experiments/toxic-routing-optimization.md) · [Chronological experiment notes](group_project/project-sync.md)

The collection contains 44 study documents, 97 experimental figure files (including PNG/PDF versions), 2,764 result CSVs and 205 JSON files with study parameters or aggregate results. It also includes the proposal, method scripts and supporting figures. One CSV row represents a method, configuration, seed, audit replicate, or another group of observations. The complete file index records the row count, byte size and SHA-256 of each file.

The main cross-task figures use frozen token rates. Results marked API-only cover provider usage. First-use and cold-compute figures include additional costs. Random and NN selection, LR-only quality, interrupted or failed audits and full fallback remain identifiable in their own reports. The Windows/Qwen handoff documents a deferred idea.

## Downloads

[Complete collection](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/project6-research-results.zip) · [All experimental figures](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/project6-figures.zip) · [All result tables and study metadata](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/project6-result-tables.zip) · [File index](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/file-index.csv) · [Proposal](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/project-proposal.pdf)

Figure and table links in the reports open either an individual file or the ZIP for its experiment. Extracting the complete collection preserves the original directory layout and displays the figures alongside the reports.

## Experiments

| Experiment folder | Result CSVs | Figure files | Study JSONs |
| --- | ---: | ---: | ---: |
| [dbpedia-film-10k-p001-v1](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-dbpedia-film-10k-p001-v1.zip) | 17 | 7 | 41 |
| [dbpedia-film-fresh-10k-p001-v1](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-dbpedia-film-fresh-10k-p001-v1.zip) | 3 | 2 | 6 |
| [dbpedia-plant-payoff-v1](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-dbpedia-plant-payoff-v1.zip) | 12 | 2 | 17 |
| [dbpedia-plant-preparation-v1](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-dbpedia-plant-preparation-v1.zip) | 0 | 0 | 3 |
| [dbpedia-rarity-10k-50k-p0001-v1](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-dbpedia-rarity-10k-50k-p0001-v1.zip) | 6 | 2 | 15 |
| [dbpedia-scale-10k-50k-p001-v1](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-dbpedia-scale-10k-50k-p001-v1.zip) | 6 | 2 | 14 |
| [deepseek-smoke-2026-12-07](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-deepseek-smoke-2026-12-07.zip) | 0 | 0 | 6 |
| [lr-stage-diagnostics-v1](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-lr-stage-diagnostics-v1.zip) | 389 | 36 | 4 |
| [rare-positive-grid-ab-v1](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-rare-positive-grid-ab-v1.zip) | 50 | 2 | 6 |
| [toxic-b-scale-v1](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-toxic-b-scale-v1.zip) | 62 | 2 | 26 |
| [toxic-conversations-payoff-v1](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-toxic-conversations-payoff-v1.zip) | 18 | 2 | 23 |
| [toxic-conversations-preparation-v1](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-toxic-conversations-preparation-v1.zip) | 0 | 0 | 3 |
| [toxic-deep-dive-v1](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-toxic-deep-dive-v1.zip) | 5 | 2 | 2 |
| [toxic-prompt-ab-v1](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-toxic-prompt-ab-v1.zip) | 0 | 0 | 2 |
| [toxic-prompt-b-payoff-v1](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-toxic-prompt-b-payoff-v1.zip) | 4 | 2 | 3 |
| [toxic-routing-j5-v1](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-toxic-routing-j5-v1.zip) | 8 | 2 | 4 |
| [training-budget-ab-v1](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-training-budget-ab-v1.zip) | 33 | 4 | 4 |
| [training-budget-grid-v1](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-training-budget-grid-v1.zip) | 514 | 26 | 16 |
| [workplan-no-jev-v1](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-workplan-no-jev-v1.zip) | 1637 | 4 | 9 |
