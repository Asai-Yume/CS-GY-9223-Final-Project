# Project 6 研究总览

**给一张表和一个自然语言条件，例如“找出描述电影的记录”，我们想知道，在满足指定质量要求的前提下，怎样执行这次查询最便宜。** 每条都问 DeepSeek 有一个已知的成本。训练一个便宜的小模型可以跳过很多行，但选训练例子、复核、抽查和失败后补查都要花钱。省下的调用费刚好抵消这些开销的地方，就是我们研究的 **break-even**。[原 proposal，第 3 节](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/project-proposal.pdf)

在找电影这次查询里，每条真正描述电影的记录都是一个 **positive**。假设 10,000 条里只有 10 部电影，随机选 1,000 条训练，平均只会选中 1 部。哪怕找到了这一部，小模型能否同时认出动画、纪录片和短片，仍需用其他记录检验。

## 实验怎么做

1. **建立 Full scan。** 在 DBpedia-14、Jigsaw、Toxic Conversations 和 Banking77 上固定各自的 filter，用 DeepSeek Flash non-thinking 逐行回答 yes/no。主实验覆盖 574,866 个不同的「记录 × filter」组合，其中复用了 9,000 个 pilot 回答。保存逐行预测，用 API 回执算费用，用 dataset reference labels 检查判断对错。[Full scan 质量与覆盖](experiments/workplan-results.md#新-full-scan-与-public-research-对照)
2. **在同一张表上比较不同做法。** Full scan 每行都问。Random proxy 随机选例子给 DeepSeek 标注，用固定的 MiniLM embeddings 和 Logistic Regression（LR）学习判断。NN proxy 已经找到一条 DeepSeek 判 yes 的记录后，会优先选内容相似的记录，同时保留随机探索。这一步叫 **discovery**。部署时根据 LR score 决定哪些行交给 DeepSeek 复核（**routing**），再随机抽查自动处理的行（**audit**）。证据不足就扩大检查，必要时把余下记录全部交给 DeepSeek（**fallback**）。另一个对照 TAR 会把最可能匹配的记录排在前面，分批交给 DeepSeek，按停止规则结束。[策略与实现约定](project-materials/team/DECISIONS.md)
3. **公平地计质量和成本。** 各策略重放同一份真实回答，每次执行只计自己实际读取的行，每行最多计费一次。质量按 dataset reference labels 评分。Precision 是报出的结果中有多少真的匹配，Recall 是所有真正匹配的记录中找回了多少。主表逐行按每百万 tokens 的固定人民币单价重算，input cache hit ¥0.02、input cache miss ¥1、output ¥4，并按 ¥5/小时计入首次 embeddings 和本地计算。早期只统计 API 的结果单独标明。[计价模型 · token-price-model.json](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-workplan-no-jev-v1.zip)
4. **改变任务难度。** 另用 dataset labels 模拟按次标注，控制 positive 比例（prevalence）、positive subtypes 数目、不同类别在 embeddings 里有多相似，以及表和 training budget 的大小。受控实验覆盖 10,000 至 500,000 行、0.1% 至 20% prevalence。比较 LR 本身时使用独立评估记录，另存 routing 后及 audit/fallback 后的结果。用多个共同的 random seeds 重复比较，保留训练失败和查完全表的情况。[受控实验设计与结果](experiments/workplan-paper-draft.md)

## 在各个任务上省了多少

下表采用一条可以跨任务比较的质量要求。相对同一张表的 Full scan，**每次配对测试的 human-reference Precision 和 Recall 各自最多降低 1 个百分点**。表中质量和成本列是多次运行的均值。前三项列出符合要求的实测策略中最便宜的一个，Toxic 列出后续优化的独立验证和首次整表执行。

| 数据和查询 | 行数 | 合格的执行方式 | Full scan → 该方式，Precision / Recall | Full scan → 该方式，总成本 | 节省 |
| --- | ---: | --- | --- | --- | ---: |
| DBpedia，找 film | 150,000 | TAR，连续三批找不到匹配就停 | 89.4% / 99.3% → 94.3% / 99.1% | ¥18.34 → ¥3.06 | **83.3%** |
| DBpedia，找 organism | 150,000 | NN proxy + routing + audit | 48.1% / 97.1% → 50.2% / 97.1% | ¥18.19 → ¥11.23 | **38.3%** |
| Jigsaw，找 threat | 159,571 | TAR，用独立抽取的 positives 决定何时停止 | 5.8% / 96.7% → 6.0% / 96.7% | ¥21.74 → ¥18.41 | **15.3%** |
| Toxic Conversations，已选好阈值，独立验证 | 38,642 | 双阈值 routing + 两端 audit | 13.96% / 80.39% → 13.92% / 81.50% | ¥4.17 → ¥3.48 | **16.6%** |
| Toxic Conversations，第一次处理现有整表 | 49,880 | 表内 10,000 条用来开发并计费，其他行按冻结方案处理或沿用 pilot 全扫 | 13.96% / 79.70% → 13.92% / 80.56% | ¥5.39 → ¥4.78 | **11.4%** |

Toxic 两行属于同一项实验，独立验证的评论包含在整表内。开发使用了 dataset 自带的人工 labels。以上每个最便宜的方法都针对测试过的任务和价格。如果实际业务要求 **Precision 和 Recall 都至少 90%**，film 的 TAR 达标，organism、threat、Toxic 的实测方法均未达标。如果要求 **human Recall 至少 90%，且有相对 DeepSeek 的 95% Recall certificate 或已查遍全表**，film 上最便宜的选择变成 ¥3.80 的 NN proxy。TAR 的连续三批停止规则本身不提供这项 certificate。[跨任务逐项结果](experiments/workplan-results.md#哪些任务能交付) · [Toxic 独立验证和首次执行](experiments/toxic-routing-optimization.md)

## 用 15 万条 film 看懂一次查询

给 Random 和 NN 各 1,000 个 training labels，使用同一种 LR、routing 和 audit。只换训练例子的选择方式，就能看到 discovery 对最终账单的影响。

| 执行方式 | DeepSeek 平均检查行数 | Human Precision | Human Recall | 含本地计算的总成本 |
| --- | ---: | ---: | ---: | ---: |
| Full scan | 150,000 | 89.4% | 99.3% | ¥18.34 |
| Random proxy + routing + audit | 42,816 | 91.3% | 99.2% | ¥5.48 |
| NN proxy + 相同 routing 和 audit | 29,568 | 93.1% | 99.2% | ¥3.80 |
| TAR，连续三批没有匹配就停 | 22,790 | 94.3% | 99.1% | ¥3.06 |

NN 的 29,568 行包括 **1,000 行用于训练、26,568 行用于复核、2,000 行用于抽查**。在这些数据上，先由小模型排除一批容易被 DeepSeek 误报的记录，使最终 Precision 提高。若检查一直扩展到全表，所有行就沿用 DeepSeek 的答案，API 节省归零，本地计算仍然有成本。[逐方法计数、质量与成本](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/method-comparison.csv)

## 哪些因素改变了结果

| 实验 | 观察到什么 | 对成本问题意味着什么 |
| --- | --- | --- |
| H1 能否提前发现 LR 容易漏报 | 留出整个 filter 做验证。预测 LR 的 Recall 能否达到 90%，只看 prevalence 时 AUC 为 0.847，再看实际找到多少 positives、附近已标注的记录是否同类，AUC 为 0.944 | 训练样本本身给出了风险信号。AUC 越接近 1，越能区分最终达标与失败的 LR |
| H2 选例方式 | 在 7 个受控 filter 上各给 1,000 个 labels，统一在独立的 56,000 条记录上测 LR Recall。训练表的 prevalence 为 0.1% 时，Random / discovery 为 0.3% / 13.6%。训练表改为 20% 时，两者为 91.7% / 70.6% | 在 rare 条件下定向选例能找回更多 matches，绝对 Recall 仍可能很低。在较高 prevalence 下，Random 也可能表现更好 |
| H3 检查漏报的代价 | 500,000 行、500 个 positives 的受控表上，即使已找到 500 个，按本实验的一次性零命中 audit，要取得指定 Recall certificate 仍需抽查 26,018 行。实际带 audit 的 discovery 策略在 budget 1,000 时最终检查了全表 | 训练出能发现 matches 的 LR 后，证明剩余记录可以放心跳过仍有独立成本 |
| 改变 prevalence 和表大小 | 固定早期 NN 策略。10,000 行 film、1% positives 时省 32.1% API 费，同样大小改为 0.1% 时省 0%。维持 1% 并扩到 50,000 行时省 73.0% | 算 payoff 要同时知道比例、实际有多少个 matches、固定开销由多少行分摊 |
| 改变 training budget | 在 50,000 行、1% film 的 NN 实验中测 100–5,000 共 19 档。budget 500、1,250、2,000、5,000 的 API 费分别为 ¥2.73、¥2.33、¥2.39、¥2.64，最终 Precision 都约 97% | 1,250 是这组中成本最低的一档。继续加训练例子能少复核一些行，但新 labels 也要付费 |

在最后这组里，budget 500 到 5,000 时，固定独立评估集上的 **LR 自身**从 Precision 75.9%、Recall 93.2% 变为 73.6%、98.0%。以 budget 1,250 为例，在相同的未训练行上，routing 平均纠正 91 个 LR 错误，随后 audit 平均再纠正 0.2 个。这解释了为什么不同的 LR 最终都能得到约 97% Precision。单看最终数字看不出是谁修正了错误，也看不出为此花了多少钱。[H1–H3 数据与热力图](experiments/workplan-results.md#discovery-和-audit-分别做了什么) · [19 档 training budget](experiments/training-budget-grid-report.md) · [LR、routing、audit 分阶段对照](experiments/lr-stage-diagnostics-report.md)

## 其他对照补充了什么

| 对照 | 结果及适用条件 |
| --- | --- |
| 早期 film 选例方法 | 在 1% film 的训练池选 1,000 条，用另一批 20,000 条测 **LR 自身**。下列数字为 Precision / Recall。Random 75.7% / 68.7%，NN 75.8% / 92.6%，Cluster-bandit 65.5% / 95.8%，Query-guided 76.0% / 92.0%。由 Codex 模拟人工挑 100 条，再用 Random 或 NN 补 900 条，分别为 71.6% / 91.3% 和 77.0% / 94.5%。各组都用 DeepSeek 提供训练 labels。主实验的 NN 自动选例，无需人工挑选。[选例明细](experiments/curation-study-report.md) |
| Film 怎样决定送哪些行复核 | 在早期 10,000 行开发表上测了 24 个 routing thresholds，其中 0 到 0.100 之间每隔 0.005 测一次。0.030 的平均 API cost 最低，它表示 LR score 达到 0.030 就交给 DeepSeek。把设置锁定后，在新抽的 10,000 行、1% film 表上省了 43.22% API 费，所有运行的 human Precision 和 Recall 都达到 90%。[阈值比较](experiments/threshold-grid-report.md) · [新表验证](experiments/fresh-query-report.md) |
| 换成 DBpedia plant | 50,000 行、1% plants 时，Random 和 NN 分别省 56.91% 和 68.85% API 费。降至 0.1% 时分别省 3.80% 和 11.16%。这些设置的两项 human quality 均达到 90%。[Plant 对照](experiments/plant-payoff-report.md) |
| 为什么 organism 和 threat 的 Precision 也低 | organism 的 query 写的是 living organism，数据却只把 animal 和 plant 两类算作 positives。DeepSeek 对描述人的记录回答 yes，产生 19,323 条误报，占全部误报的 86.2%。Jigsaw 的 159,571 条评论只有 478 条标为 threat，Full scan 找回 462 条，同时误报 7,557 条，所以 Recall 很高、Precision 只有 5.8%。[逐类与逐任务结果](experiments/workplan-results.md#新-full-scan-与-public-research-对照) |
| Toxic 为什么难 | 主实验的 49,880 条里，人工标为 toxic 的有 3,961 条，Full DeepSeek 报了 22,615 条，只有 3,157 条与人工答案相符。可对应原始投票的评论中，12,545 条获得零张 toxic 票却被 DeepSeek 报为 toxic。早期另一组同批 1,200 条的 prompt A/B 里，明确写入人工投票规则后 Precision 从 20.43% 升到 26.94%，Recall 从 83.19% 降到 70.80%。这些结果表明模型和人工标签的判断口径有差异，尚不能把错误归结为单一原因。[Full scan 与投票](experiments/workplan-results.md#新-full-scan-与-public-research-对照) · [Prompt A/B](experiments/toxic-prompt-ab.md) |
| Toxic 怎样省钱 | 主实验原单阈值几乎把所有评论都送给 DeepSeek，加上本地成本后 Full scan 最便宜。新策略让 LR 暂判低分为 no、高分为 yes，中间分数交给 DeepSeek，两端分别 audit。在独立的 38,642 条上，平均检查 29,522 条，10/10 次都保住 Full scan 的质量。较早的 B prompt 实验采用允许下降 2 个百分点的标准，其中 Random 和 Query-guided 在独立验证上分别省 13.84% 和 14.09% **API 费**。[双阈值与成本](experiments/toxic-routing-optimization.md) · [B prompt 的扩样实验](experiments/toxic-b-scale-results.md) |
| Jev baseline（Kai） | Kai 在 10 个 filters 上测 Jev。其 150,000 行 film 表上，Jev 的 Precision / Recall 为 98.7% / 99.0%，同批 Full DeepSeek 为 82.6% / 99.5%。在其 50,000 条 Toxic 表上，Jev 先筛、DeepSeek 只复核 Jev 报 yes 的行，DeepSeek 调用少 68.1%，Precision 从 18.0% 升到 22.2%，Recall 从 84.3% 降到 76.2%。按 Kai 的估价，两种模型合计在 off-peak 贵约 10.6%，在 peak 省约 28.7%。Kai 的数据池和 token 记录口径单列，避免把重复运行计入本机账目。[Kai 的同表对照](project-materials/team/kai-experiment-review.md) |
| Banking77 对照 | 在预先选定的 5 个 banking intents 的官方 test 上，Random LR 用 200 和 1,000 个 DeepSeek labels，平均 positive-class F1 分别是 0.547、0.625，Full DeepSeek 是 0.733。F1 综合 Precision 和 Recall。增加 labels 缩小了差距，仍有一段质量损失。[逐 intent 结果](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/banking-holdout.csv) |

**研究贡献是用同一笔账解释 break-even 在哪里发生变化。** 对 film，连最简单的 Random proxy 都能省下大量费用，选例方式和停止规则还能进一步省。对极少的 matches，核查漏报可能花掉全部节省。对 Toxic，改 routing 可以降低复现现有质量的成本，但人工参考下的 Precision 仍只有约 14%。这些实测结果构成了 break-even map，给出了不同质量要求下可以比较的执行方式。在新的 filter 上还需验证它们的质量和成本。[按任务、成本和质量要求的完整结果](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/same-quality-frontier.csv) · [Prevalence 和 training budget 热力图](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/film-training-heatmap.png) · [全部底稿索引](experiment-evidence-index.md)
