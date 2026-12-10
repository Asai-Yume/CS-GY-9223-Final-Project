# Project 6 实验报告与数据底稿

截至 2026-12-09，本地有 21 份实验报告。下表按研究顺序列出每份报告和对应底稿。要看目前的结论，可以先读[项目同步文档](project-sync.md)、[跨数据集结果](cross-dataset-results.md)和[Toxic 扩样报告](experiments/toxic-b-scale-results.md)。

## 本轮全量实验

[全量实验与 break-even](experiments/workplan-results.md) · [Paper draft](experiments/workplan-paper-draft.md) · [两轮合并费用明细](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/experiment-cost-summary.csv) · [全量结果和核验 · verification.json](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-workplan-no-jev-v1.zip) · [报告包](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/project6-research-results.zip)

## 历次实验

| 当时要回答的问题 | 实验报告 | 数据底稿 |
| --- | --- | --- |
| DeepSeek 是否按要求回答，每条调用花多少钱？ | [Smoke check](experiments/smoke-report.md)、[DBpedia film 首轮 10k](experiments/pilot-10k-report.md) | [Smoke inputs 与原始回答 · 实验文件](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-deepseek-smoke-2026-12-07.zip)、[10k 输入、参考答案、预测与费用 · 实验文件](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-dbpedia-film-10k-p001-v1.zip) |
| Random 选例训练的 LR 为什么触发 full fallback？ | [LR diagnosis](experiments/lr-diagnosis-report.md) | [错误案例、对照实验与逐条输出 · 实验文件](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-dbpedia-film-10k-p001-v1.zip) |
| 程序选例与模拟人工选例的效果如何？ | [选例实验](experiments/curation-study-report.md)、[详细结果](experiments/curation-detailed-results.md) | [各方法明细 · 实验文件](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-dbpedia-film-10k-p001-v1.zip)、模拟人工选出的 100 条及理由（本地底稿） |
| LR 把哪些记录交给 DeepSeek 时最省钱？ | [Confidence routing](experiments/confidence-routing-report.md)、[0.030 对照](experiments/threshold-003-report.md)、[步长 0.005 的 threshold sweep](experiments/threshold-grid-report.md) | [每轮费用与决策记录 · 实验文件](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-dbpedia-film-10k-p001-v1.zip)、[各 threshold 汇总 · summary.csv](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-dbpedia-film-10k-p001-v1.zip) |
| 换一批数据、扩大到 50k 后还能省钱吗？ | [独立新 10k](experiments/fresh-query-report.md)、[10k / 50k 对照](experiments/scale-query-report.md) | [新 10k · 实验文件](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-dbpedia-film-fresh-10k-p001-v1.zip)、[10k / 50k 底稿 · 实验文件](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-dbpedia-scale-10k-50k-p001-v1.zip) |
| Positives 更少时，哪种选例方法还能省钱？ | [0.1% 实验](experiments/rarity-query-report.md)、[多档 positive rate 与选例 A/B](experiments/rare-positive-grid-ab-report.md) | [0.1% 的预测与费用 · 实验文件](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-dbpedia-rarity-10k-50k-p0001-v1.zip)、[各档各方法的逐轮结果 · grid-runs.csv](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-rare-positive-grid-ab-v1.zip) |
| 多给 LR 一些 training examples 是否划算？ | [1,000 / 2,000 A/B](experiments/training-budget-ab-report.md)、[19 档 training budget](experiments/training-budget-grid-report.md) | [配对结果与图 · 实验文件](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-training-budget-ab-v1.zip)、[19 档明细、汇总与热力图 · 实验文件](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-training-budget-grid-v1.zip) |
| LR 自己的 Precision / Recall 有多少？后面的 routing、audit 和 fallback 花了多少钱？ | [LR 与各阶段成本](experiments/lr-stage-diagnostics-report.md) | [LR 指标 · model-diagnostics.csv](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-lr-stage-diagnostics-v1.zip)、[各阶段明细 · policy-stage-diagnostics.csv](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-lr-stage-diagnostics-v1.zip) |
| 相同设置换到 DBpedia plant 后怎样？ | [Plant payoff](experiments/plant-payoff-report.md) | [实验输入与参考答案 · 实验文件](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-dbpedia-plant-preparation-v1.zip)、[原始回答、LR 输出与成本 · 实验文件](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-dbpedia-plant-payoff-v1.zip) |
| 换成 Toxic 评论后，问题出在模型、prompt 还是标注标准？ | [原 prompt 的 payoff](experiments/toxic-payoff-report.md)、[人工投票与错例分析](experiments/toxic-deep-dive.md) | [实验输入 · 实验文件](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-toxic-conversations-preparation-v1.zip)、[原始回答与成本 · 实验文件](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-toxic-conversations-payoff-v1.zip)、逐条投票匹配（本地底稿） |
| 同一批 1,200 条评论上，改 prompt 有什么效果？ | [Prompt A/B](experiments/toxic-prompt-ab.md)、[新 prompt 下的 proxy payoff](experiments/toxic-prompt-b-payoff.md) | 逐条 A/B 对照（本地底稿）、[不同配置的运行明细 · 实验文件](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-toxic-prompt-b-payoff-v1.zip) |
| 小样本结果能否推广到 49,880 条？ | [Toxic 扩样与独立验证](experiments/toxic-b-scale-results.md) | [独立验证及全量结果表](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/toxic-prompt-b-transfer.csv)、[Full scan baseline · full-baselines.csv](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-toxic-b-scale-v1.zip)、逐条回答与费用（本地底稿） |

## 怎么复查一条结果

以 Toxic 扩样为例，报告里的 49,880 条可以按 `row_id` 对齐以下三份文件。

1. 评论原文（本地底稿）和数据集的参考答案（本地底稿）记录每条评论的内容，以及数据集是否将它标为 toxic。
2. DeepSeek 逐条回答表（本地底稿）记录 yes/no、API cost、调用次数和 response ID。最初 1,200 条的原始 B 回包在pilot（本地底稿），其余在扩样回包（本地底稿）。[扫描核验 · scan-verification.json](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-toxic-b-scale-v1.zip)对齐了 49,880 条评论和 49,882 份 B 回包，包含同一条评论的重试。
3. [独立验证的各方法底稿 · 实验文件](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-toxic-b-scale-v1.zip)保存每个配置与 seed 的运行结果。Full scan 的费用来自实际 API usage，proxy 费用按该策略在回放中实际读取的行累计。同一原始回答可以用来比较多种策略。[策略核验 · policy-verification.json](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-toxic-b-scale-v1.zip)

## 原始数据、proposal 和计划

| 材料 | 本地文件 |
| --- | --- |
| DBpedia-14 | Train parquet（本地底稿）、test parquet（本地底稿） |
| Toxic Conversations 50k | Train 和 test、来源说明、准备脚本（本地底稿）、版本和 SHA-256（本地底稿） |
| Civil Comments 人工投票 | 4 个原始 parquet（本地底稿）、[来源版本、逐文件 SHA-256 与文本匹配规则 · vote-provenance.json](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-toxic-deep-dive-v1.zip)。49,880 条中有 48,998 条唯一匹配，另有 882 条对应多个原始记录。 |
| 课程第 6 题与 proposal | [课程原始题目](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/blob/a147b17b1f1b65b72583e7ac643cd60d55d05768/docs/project6-handout.md)、[CS-GY 9223 proposal](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/project-proposal.pdf)、[较早的 PDF · CSGY_9033_Proposal.pdf](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/project6-research-results.zip)。两份 PDF 的提取正文只有首页课程号不同。 |
| 实验设计 | [候选方法](candidate-methods-plan.md)、[payoff pilot](payoff-pilot-plan.md)、[Full scan 费用估算](full-scan-cost-estimate.md)、[rare positives](rare-positive-ab-plan.md)、[budget A/B](training-budget-ab-plan.md)、[budget grid](training-budget-grid-plan.md) |
| 代码、图片和历史记录 | [实验与核验脚本](experiments/)、[参考截图及早期审阅文件](project-materials/)、DBpedia 历史校验清单（本地底稿）。DBpedia 的逐条实验底稿见上表各阶段。 |

## 归档范围

解压后打开 `README.md`，可以阅读 21 份实验报告、项目进展、跨数据集总结和成本报告，以及正文引用的图表。[仅报告 ZIP](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/project6-research-results.zip)

原始数据、逐条回答和费用记录可通过上表直接在项目目录中查阅。此前全量归档的文件清单和校验记录另存于校验记录目录（本地底稿）。

组员的 [handoff](project-materials/team/team-handoff.md) 和[分工原文](project-materials/team/work-plan.md) 均已本地保存。Boqing 的 DeepSeek 原始回执已按 response ID 核账。复现 Kai 自己的数值还需要他的私有代码、150k row IDs、EmbeddingGemma vectors 和 J4 逐轮表。[Boqing 底稿和历史费用](experiments/workplan/B1.md)

之前的两份在线材料保留原链接。Google Docs 提示重新验证账户，Overleaf 显示当前账户没有项目权限，本次未取得在线草稿和 LaTeX 源码。已取得的 proposal PDF、项目同步文档和实验报告均在本地。[Google Docs 研究草稿](https://docs.google.com/document/d/1ttjwvM8eVRf3VfXW6izzHU-Hh8FayFarBxkBGWzt7x0/edit?tab=t.0) · [Overleaf 项目](https://www.overleaf.com/project/6acc189fe20d1f6fe9eceafa)
