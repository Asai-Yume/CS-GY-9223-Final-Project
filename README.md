# When Do Proxy Models Pay Off?

*Cost and Quality of Rare-Event Semantic Filtering*

Kai Kang and Boqing Xin · NYU Tandon School of Engineering · CS-GY 9223 Data Engineering, Fall 2026

[Read the paper (PDF)](report/project-6-report.pdf) · [Download the Overleaf source](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/project-6-report-v4.1/project-6-overleaf-v4.1.zip) · [Reproduce the figures and tables](report/REPRODUCE.md)

A semantic filter asks a question about each record, such as “Is this entry about a film?” A full scan sends every row to a large language model (LLM). An alternative trains a small classifier (a *proxy*) on a labeled sample, verifies likely matches, and audits some of the rows it would skip. **When does that cost less at the required precision and recall?**

## Results

We compared full DeepSeek scans with logistic regression trained on random or actively selected examples and with technology-assisted review (TAR), which reviews likely matches first. Quality is measured against dataset reference labels. The table uses fixed DeepSeek token prices and includes the embeddings and local compute each policy needs.

| Query (share of rows that match) | Evaluated policy | Full scan → policy (CNY) | Policy precision / recall |
| --- | --- | ---: | ---: |
| DBpedia film (7.14%) | Nearest-neighbor sampling + audited proxy | 18.34 → 3.80 | 93.1% / 99.2% |
| DBpedia organism (14.29%) | Nearest-neighbor sampling + audited proxy | 18.19 → 11.23 | 50.2% / 97.1% |
| Jigsaw threat (0.30%) | Ranked review with an independent stopping sample | 21.74 → 18.41 | 6.0% / 96.7% |
| Toxic Conversations (7.94%) | Audited proxy with two score thresholds | 5.39 → 4.78 | 13.9% / 80.6% |

Each policy was allowed to lose at most one percentage point in either metric against its paired full scan on every run. Only film had a policy that also reached 90% precision and 90% recall in every run. The Toxic cost includes threshold selection. [Workload results](reports/B1.md)

**The audited proxy saved 79.3% on the original 150,000-row film pool.** With only one film per thousand rows (0.1%), it paid for every row in 73 of 75 runs. This experiment held the prompt and 1,000-label budget fixed across tables of 10,000, 50,000 and 100,000 rows. At 100,000 rows, avoided calls saved about CNY 0.12 and local compute cost CNY 0.20 on average. [Table-size experiment](reports/B2.md)

**The audit’s choice of labeler matters.** We tested DeepSeek and Jev, a specialized yes/no model. Where either labeler produced at least nine false positives per true positive, about 35% of its certified random-sample proxy runs fell below 90% recall against the reference labels. [Certification study](reports/J7.md)

## Reproduce the table-size result

From the repository root, rebuild the size comparison offline using Python 3 and its standard library.

```sh
python3 report/scripts/film_size_table.py
```

The script checks all 75 runs and rebuilds the summary and LaTeX table from confusion counts, token usage and local runtime. [Paired runs](report/data/film-size-runs.csv) · [Summary CSV](report/data/film-size-summary.csv) · [LaTeX table](report/tables/film-size.tex)

## Shared artifacts

The research archive includes reports, figures and result tables, including a transfer test on five Banking77 intents. Row-level replay also requires the team’s frozen inputs, embeddings and model responses. The manifest lists the certification-study archives and checksums. [Research downloads](research/README.md) · [Artifact manifest](ARTIFACTS.md)

The repository contains both studies’ implementations. The certification study also includes its unit tests and pinned Python 3.13/CUDA environment. [Cost-study code](research/boqing/group_project/experiments/workplan/) · [Certification code](src/needle/) · [Tests](tests/) · [Pinned environment](requirements.txt)
