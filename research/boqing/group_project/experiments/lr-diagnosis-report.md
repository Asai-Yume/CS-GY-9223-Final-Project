# LR diagnosis and candidate improvement

日期：2026-12-08。状态：**使用现有 10k development pool / oracle cache 完成离线诊断，新增 API calls=0。** 这是 development evidence；candidate 已按本 pool 结果选出，尚无独立 confirmation。原 baseline artifacts 保留不变。

## Main finding

原来的失败同时涉及 sample composition 和 model configuration。单独改 regularization / threshold，不能救回小 budget 的 Random baseline；换成 NN discovery 后，C=1 仍不足，C=10 才在本 pool 的 5 个 seeds 中均通过相同 audit，并在 full census 之前停止。

## Controlled comparison

共同条件：同一 10k rows / 1% reference positives、training budget=1,000、同一个 initial100、相同 frozen MiniLM、threshold=.5、同一 audit / quality targets。C=1 与 C=10 的 2×2 对照用于区分 sampler 和 regularization 两项改变。

| Sampler / LR | Training oracle positives | Pre-audit precision | Pre-audit recall | Audit pass | Mean unique oracle labels | Mean logical API cost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Random, C=1 | 7–10 | 68.2%–75.7% | 58%–90% | 0/5 | 10,000.0 | ¥1.7981 |
| Random, C=10 | 7–10 | 73.8%–81.4% | 51%–80% | 0/5 | 10,000.0 | ¥1.7981 |
| NN, C=1 | 85–90 | 86.0%–89.1% | 98%–98% | 0/5 | 10,000.0 | ¥1.7981 |
| NN, C=10 | 85–90 | 91.4%–93.2% | 96%–96% | 5/5 | 8,200.4 | ¥1.4734 |

**Pre-audit quality 是 query output 的 quality：已查询 training rows 保留 DeepSeek labels，remaining rows 才由 LR 判断。** 它不等于 standalone LR 的 unseen-example accuracy。NN 先发现 85–90 个 oracle positives，所以很多最终 matches 在 training acquisition 阶段已找到；不能把整体 recall 的提升全部归功于 LR generalization。

NN+C=10 的 unaudited remaining subset 只有很少 positives，reference precision 约 50%–60%、recall 约 63.6%–75%；这个 conditional subset 与 Random 的 remaining subset 不同，不能直接据此比较两个 classifier 的 generalization。主要 task metric 始终是完整固定 query pool 的最终输出。

[Development diagnostic comparison · diagnostic-comparison.png](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-dbpedia-film-10k-p001-v1.zip)

## 为什么原 LR 不达标

1. **Rare-positive examples 少，且 hard negatives 有区分难度。** Random 在 1,000 labels 中只有 7–10 oracle positives。以 seed=11 / C=1 为例，28 个 false positives 分别是 Artist=8、Company=6、WrittenWork=9、Album=4、EducationalInstitution=1；不少内容与 films 有关，但主体不是 film。另有 13 个 false negatives。
2. **Threshold 不是唯一问题。** Random budgets 200/500/1000，以及额外诊断的 2500，分别测试 C=.1/1/10/100。对每个可训练 run，甚至用整个 development pool labels 搜索所有 score cutoffs，也没有同时达到 90% precision / recall 的 threshold，oracle-relative 和 reference-relative 都如此。这只是乐观诊断，不是合法的免费 deployment tuning。
3. **Regularization 与 acquired samples 有 interaction。** 单独把 Random 的 C 从 1 改到 10 仍失败。NN 发现 85–90 个 positives 后，C=1 的 pre-audit precision 仍只有约 86%–89%；C=10 则达到 91.4%–93.2%，recall=96%。在 NN 同一 training set 上，C=1 的 training predictions 也有 26–27 个 FP，C=10 降至 8–9，支持 default regularization 对该 acquired sample 存在 underfitting 的解释；不是说更大的 C 总是更好。
4. **没有发现当前检查覆盖的 alignment / convergence / truncation 问题。** 原 15 policies 的 metrics / audit decisions 可精确复现；embeddings 的 row hash、norm、finiteness 通过检查；grid 无 convergence warnings。全 pool 仅 3 条超过 256 tokens，seed=11 的 41 个 errors 中没有 truncation。Random / budget1000 的 5 个 training sets 中，4 个与 reference labels 没有 label disagreement，另一个只有 2 个；reference-label ablation 仍无法达标，说明 oracle label noise 不是这组 Random 失败的主要解释。

`C` 在 sklearn 中是 regularization strength 的倒数，C=10 比 C=1 的 regularization 弱。[LogisticRegression 1.6.1 documentation](https://scikit-learn.org/1.6/modules/generated/sklearn.linear_model.LogisticRegression.html)。Threshold tuning 必须与 independent evaluation 区分；不能在同一批 final labels 上挑最好的 threshold 再声称泛化。[Threshold tuning guidance](https://scikit-learn.org/1.6/modules/classification_threshold.html)。

## 如何避免 full fallback，以及还剩多少 cost

NN implementation 遵循此前 plan：同一 initial100；batch10；有 positive anchor 后每轮 2 个 global uniform samples + 8 个 max-cosine neighbors；没有 anchor 时整轮 random。只在 batch 选定后获取其 cached oracle labels，已查询 rows 不重复计数。没有免费 positive seeds，也没有用 reference labels 指导 acquisition。

NN+C=10、budget1000 的 5 个 runs 在 80% audit checkpoint 通过：累计 **8,200–8,201 unique oracle labels**，剩余约 1,800 rows 无需 oracle labels。原来的 precision / recall targets、delta=.05、5 looks / two strata、finite-population intervals 均未放宽。

- Mean logical API cost：**¥1.4733744**，相对 Full DeepSeek 的 ¥1.798081 减少 **18.06%**。
- Final reference precision：**95.10%–97.03%**；final recall：**97%–98%**。这次 final outputs 保留未查询 rows 的 proxy decisions，因此不再必然与 Full DeepSeek 相同。
- 本次所有方法都读取同一份 cache；真实新增 API spending=0。每个 query policy 仍独立承担其 deployment logical label / token cost。
- 每个 query 只剩约 **¥0.325** 可用于支付额外 embeddings / sampler / fitting / audit overhead。NN sampler 到 1000 的本地 selection runtime 约 .08–.09 秒，既有 embedding compute 为 11.01 秒；local compute 尚未赋予人民币 rate，不能把 18.06% 写成 end-to-end monetary savings。
- NN 有 sequential acquisition rounds；replay 的 CPU runtime 不包含实际 API round-trip waiting。因此这里也没有证明 latency 比 Full scan 更低。

另一个值得保留的 negative control：NN / budget500 / C=100 有 4/5 runs audit pass，但直到 100% census 才 pass，API savings 仍为 0。**“没有 fallback”本身不是成功标准；必须同时检查 unique labels、quality 和 total cost。**

## Audit 仍然是明显成本项

即使假设一个与 oracle 完全一致的 ideal proxy，沿用相同 audit、training budget1000 时仍需查询约 5,500 rows 才 pass。这是当前 conservative protocol 的 thought experiment，不是任何 audit algorithm 的理论 lower bound。实际 NN+C=10 需要约 8,200 rows：discovery 已改善 quality，但 certification 仍消耗大部分潜在 savings。

单纯扩大 Random training budget 也没有解决 payoff：到 5,000 labels 时，部分 thresholds 在 full-pool diagnostic 中可行；固定 threshold=.5 / C=100 只出现 1 个 audit pass，而且仍消耗全部 10k labels。增加训练费用必须同时看剩余 audit cost。

## 下一步的明确实验

1. 将 **C=10、threshold=.5、budget=1000、NN 20% exploration** 作为 development-selected candidate 冻结。Random comparator 同样改用 C=10；原 C=1 保留作 ablation，不能用不同 LR hyperparameters 把 sampler 的 contribution 混在一起。
2. 在未参与本轮诊断的 official test split 构建一个新的 10k / 1% confirmation pool。先处理 cross-split duplicates，再固定 row IDs / negative-class mixture。所有 methods 共用同一 pool、oracle prompt 和 audit protocol。
3. 比较 Full DeepSeek、Random+C10、NN+C10 的全部 5 paired seeds；报告每个 run，不挑最好 seed。不在 confirmation 上再改 C / threshold。记录 pre-audit quality、final reference quality、audit pass、unique labels、API CNY 和 local-compute valuation sensitivity。
4. Confirmation 后，再扩到不同 N / prevalence 和其他 datasets，检查 18% savings 是否稳定、audit 是否成为主要 break-even constraint。Cluster-bandit / Jev 尚未因此完成。

这条路线不会保证最终一定有 savings；如果新 pool 失败，也应保留该结果。当前 evidence 的范围只到这个 development pool。

## Reproducibility / artifacts

- [Controlled comparison CSV · controlled-comparison.csv](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-dbpedia-film-10k-p001-v1.zip)
- [Random C / budget grid · grid-summary.csv](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-dbpedia-film-10k-p001-v1.zip)
- [NN trajectories and results · nn-results.json](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-dbpedia-film-10k-p001-v1.zip)
- [Error pattern summary · error-pattern-summary.json](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-dbpedia-film-10k-p001-v1.zip)
- [Proposed confirmation config · proposed-confirmation-config.json](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-dbpedia-film-10k-p001-v1.zip)
- [Diagnostic validation · diagnostic-validation.json](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-dbpedia-film-10k-p001-v1.zip)

`diagnose_lr.py` 重现原 runs、做 matched regularization / budget grid 和 threshold upper-envelope diagnosis；`diagnose_discovery.py` 做 NN、reference-label ablation 和 ideal-audit diagnostics。Threshold scan 已与 100 个 brute-force toy cases 对照，包括 tied scores 与不预测任何 unknown positive 的情况。原 audit interval inversion 的小 population 对照仍保留。

Candidate 的 5 个 seeds 已另存 row-level output provenance，并从 selection / scores 独立重建核对：[Candidate verification · candidate-verification.json](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-dbpedia-film-10k-p001-v1.zip)。每个 run 有 1,799–1,800 rows 保留 proxy output，最终与 Full oracle 有 1–4 个 row-level differences；不是 full fallback 后复制全表结果。原始 inputs、embeddings、baseline summaries 与 10,000 raw responses 的 hashes 均确认未被本轮诊断改变。
