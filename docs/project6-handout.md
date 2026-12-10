# Course handout: Project 6 (Fall 2026), verbatim text

Project 6: Proxy Models for Needle-in-a-Haystack Semantic Filters

Overview

Your goal is to find out when cheap proxy models can safely replace an LLM inside a semantic filter, and to build a better proxy when positives are rare. A strong project ends as a short paper with a clear claim, a reproducible benchmark, and evidence that supports the claim.

Databases now support SQL queries like WHERE AI.IF('the ad sells a real shark product', description). Calling an LLM on every row costs too much at millions of rows. A proven shortcut is to have the LLM label a small sample, train a small classifier (the proxy) on those labels, and run the proxy on the rest.

That shortcut works well when the rows you want are common. Many real filters are needle-in-a-haystack tasks, where 0.1–5% of rows match: wildlife trafficking ads, threats in comment streams, relevant papers in a corpus. A random sample of 500 rows may then contain only a handful of positives, all of the same kind, and the proxy fails.

This handout is a map, not a recipe. It suggests questions, datasets, readings and milestones. You choose the question, and you may change it as you learn. What we require is a sharp hypothesis, an honest evaluation, and a written argument.

Background: two papers and the gap between them

The project starts from two SIGMOD papers. One makes proxies fast and practical. The other finds rare positives. Neither does both.

Chung et al. (SIGMOD 2026), proxy models in BigQuery and AlloyDB. The system embeds each row and labels about 200–1,000 randomly sampled rows with Gemini. It then trains a logistic regression with class weighting on those labels and runs it on the whole table. If the proxy's F1 on the sample comes within a threshold τ of the LLM's, the proxy is used; otherwise the system falls back to the LLM. The result is 100× or more lower cost and latency with similar quality on 11 benchmarks. Read closely for what the paper leaves open:

  • Imbalance in most benchmarks is mild: the ratio of majority to minority class is at most about 12:1 (their Table 3).

  • Their fixes for imbalance (class weights, SMOTE, downsampling) rebalance labels already in hand. None of them finds rare positives.

  • Their stratified active-learning sampler is 51,639× slower than random sampling (Table 10), so random sampling is the default.

  • When positives are truly rare (SciFact, FIQA, SCIDOCS), they call training "near impossible" and fall back to the LLM (§5.3). §6.2 names this needle-in-a-haystack case as open.

  • Quality is reported as proxy F1 divided by LLM F1, and the fallback decision uses accuracy on the training sample. Both can look fine when both models are poor, or when the sample holds only a few positives.

Barbosa et al. (SIGMOD 2025), LTS (Learn to Sample) for wildlife ads. Here only about 5% of crawled ads are relevant. LTS clusters the ads once and uses a Thompson-sampling bandit to choose which cluster to sample next. Within a cluster it prefers rows the current model predicts positive. GPT-4 labels the chosen rows, and a BERT classifier is retrained each round. Models trained on LTS samples reach F1 0.82–0.94 against expert labels, beat random and keyword-based sampling, and come close to zero-shot GPT-4 for $40 of labeling per task, versus $320–$14,000 to run GPT-4 on every ad. LTS was built for offline triage that runs for hours, not for an interactive query.

The gap. Can we get LTS-quality proxies at query-engine speed, and tell reliably when a proxy is good enough? Your project should add evidence on some part of this question.

Research directions

Pick one direction as your main question, or combine two. The questions below are starting points; a well-argued question of your own is welcome.

A. Where do proxies break? Build a benchmark that varies one factor at a time and map where the random-sample proxy stops working.

  • Share of positives: 20%, 5%, 1%, 0.5%, 0.1%.

  • How hard the predicate is: a broad topic vs. a fine distinction with exclusions ("shark products, but not fossils or single teeth").

  • How well classes separate in embedding space. Chung et al.'s separability score is one measure; propose a better one if you can.

  • Label quality: a strong vs. a weak LLM as labeler.

A good outcome is a small set of measurable signals that predict proxy failure before the full table is processed.

B. Finding positives cheaply. Design a sampler that finds diverse positives within a fixed budget of LLM labels. Ideas to try:

  • LTS-style cluster bandits with a logistic-regression proxy inside the loop, so each retraining step takes milliseconds instead of minutes.

  • Seeding the search with the embedding of the query prompt itself.

  • Similarity search around the positives found so far (SEALS, AnchorAL).

  • Asking the LLM to write synthetic positives, or keyword rules, to start the search.

Measure positives found per LLM call, how many distinct kinds of positives are found, and final F1 on gold labels.

C. Knowing when to trust the proxy. The fallback decision is only as good as the estimate of proxy quality. Study how to estimate a proxy's precision and recall from few labels when positives are rare. Candidates include stratified or importance-weighted estimates, active testing, and statistical guarantees in the style of SUPG. Test whether your rule falls back when it should and stays with the proxy when it can.

D. Beyond one binary filter. Extend the question to a harder operator: rare classes in multi-class labeling (AI.CLASSIFY), filters over text plus images, semantic joins with very few matches, or proxies reused across related queries.

E. The cost model. Include every cost: embedding the table, LLM labels, sampling, training, inference, and the cost of a fallback. When does an expensive sampler pay for itself? Where are the break-even points in table size and share of positives?

Suggested datasets

Use at least three datasets: one that reproduces Chung et al., one with naturally rare positives, and one with a nuanced predicate. Every evaluation dataset needs gold labels written by people, not only LLM labels, so you can measure real quality.

  --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
  Dataset                                                                                                Size                                                        Why it is useful                                                                                                                                                                                                                                                                Gold labels
  ------------------------------------------------------------------------------------------------------ ----------------------------------------------------------- ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- -----------------------------
  MTEB classification sets (Amazon Polarity, Toxic Conversations, Emotion, Banking77, Tweet Sentiment)   10K–400K rows each                                          The benchmarks Chung et al. used. Reproduce their results, then remove positives to set any share of positives you want.                                                                                                                                                        Yes

  Classic topic sets: Reuters-21578 (R8, R52) and 20 Newsgroups                                          About 8K–20K documents each                                 Easy topic predicates where proxies should succeed: a useful control. R52 has many tiny classes, good for rare classes in multi-class labeling (direction D). 20 Newsgroups is balanced, so one-vs-rest gives about 5% positives and removing positives sets any lower share.   Yes

  Jigsaw Toxic Comments                                                                                  159,571 comments                                            Naturally rare labels: threat 0.30%, identity hate 0.88%, severe toxic 1.00% (label counts).                                                                                                                                                                                    Yes

  Civil Comments                                                                                         ~2M comments                                                Seven toxicity scores from 0 to 1. Choosing the cutoff sets the share of positives, from common to very rare. CC0 license.                                                                                                                                                      Yes (scores)

  BEIR (SciFact, FiQA, SCIDOCS, NFCorpus, TREC-COVID)                                                    3.6K–171K documents                                         Turn each query into a filter ("is this document relevant to Q?"). Relevant documents per query range from 1.1 (SciFact) to 493.5 (TREC-COVID): the regime where Chung et al. fell back to the LLM.                                                                             Yes

  Wildlife ads (LTS)                                                                                     14,533 shark, 152,495 leather, 699,907 animal-product ads   Real triage with about 5% positives and fine exclusions (fossils, synthetic leather). Text and images. Data is linked from the repo.                                                                                                                                            ~500 expert labels per task

  CUAD legal contracts                                                                                   510 contracts, 41 clause types                              Split contracts into passages; many clause types are rare and legally subtle. 13,000+ labels by lawyers, CC BY 4.0.                                                                                                                                                             Yes

  arXiv metadata                                                                                         1.7M+ papers                                                Write your own nuanced filters ("proposes a new benchmark for tabular data"). Tests whether results hold on predicates nobody has tuned for.                                                                                                                                    You build ~500

  Amazon Reviews 2023                                                                                    571.54M reviews, 33 categories                              Rare, subtle predicates such as "the review reports a safety hazard". Images allow multimodal filters. Use one category.                                                                                                                                                        You build ~500
  --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

If you write your own gold labels, use two annotators on at least 100 items and report agreement. Treat the LLM's labels as a second, noisy source, not as the truth.

Readings

Everyone reads the two core papers. After that, read the group closest to your direction, and skim one other group.

Core (everyone)

  • Chung et al. 100x Cost & Latency Reduction: Performance Analysis of AI Query Approximation using Lightweight Proxy Models. SIGMOD 2026.

  • Barbosa et al. A Cost-Effective LLM-based Approach to Identify Wildlife Trafficking in Online Marketplaces. SIGMOD 2025. Code and data.

Semantic operators and LLM query engines

  • Dai et al. UQE: A Query Engine for Unstructured Databases. NeurIPS 2024. The proxy idea Chung et al. build on.

  • Patel et al. Semantic Operators and Their Optimization (LOTUS). PVLDB 18, 2025. Model cascades with accuracy guarantees.

  • Russo et al. Abacus: A Cost-Based Optimizer for Semantic Operator Systems. 2025.

  • Zeighami, Shankar, Parameswaran. Cut Costs, Not Accuracy: LLM-Powered Data Processing with Guarantees. Proc. ACM Manag. Data. Code (BARGAIN).

  • Chen, Zaharia, Zou. FrugalGPT. TMLR 2024. Cascades of LLMs of different cost.

Proxy models in databases (the older line of work)

  • Kang et al. NoScope: Optimizing Neural Network Queries over Video at Scale. PVLDB 2017.

  • Lu et al. Accelerating Machine Learning Inference with Probabilistic Predicates. SIGMOD 2018.

  • Kang et al. Approximate Selection with Guarantees using Proxies (SUPG). PVLDB 2020. Key for direction C.

  • Kang et al. TASTI: Semantic Indexes for Machine Learning-based Queries over Unstructured Data. SIGMOD 2022. Embedding clusters shared across queries.

Finding rare positives

  • Attenberg and Provost. Why Label When You Can Search? KDD 2010. Search, not active learning, under extreme imbalance.

  • Coleman et al. Similarity Search for Efficient Active Learning and Search of Rare Concepts (SEALS). AAAI 2022.

  • Lesci and Vlachos. AnchorAL: Computationally Efficient Active Learning for Large and Imbalanced Datasets. NAACL 2024.

  • Settles. Active Learning Literature Survey. University of Wisconsin–Madison, 2009. Background.

  • Chapelle and Li. An Empirical Evaluation of Thompson Sampling. NeurIPS 2011. The bandit behind LTS.

Evaluating with few labels, and LLMs as labelers

  • Kossen et al. Active Testing: Sample-Efficient Model Evaluation. ICML 2021.

  • Gilardi, Alizadeh, Kubli. ChatGPT Outperforms Crowd Workers for Text-Annotation Tasks. PNAS 2023. Read it alongside LTS Table 6, which shows that label quality depends strongly on the LLM.

  • He and Garcia. Learning from Imbalanced Data. IEEE TKDE 2009. Reference for resampling and reweighting.

