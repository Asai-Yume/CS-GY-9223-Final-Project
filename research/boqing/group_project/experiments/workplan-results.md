# Project 6 · 什么时候值得少调用 DeepSeek？

这轮新做的 150,000 行 film 表提供了一个直接的对照。按同一套 token 单价，让 DeepSeek 每行都看，API 费用是 **¥18.34**，human Precision / Recall 为 **89.4% / 99.3%**。用 NN routing 加 lean audit，5 个 seeds 平均只需查 **29,568 行**，API 费用 **¥3.50**，Precision / Recall 为 **93.1% / 99.2%**。有些无关的记录容易被 DeepSeek 误报，小模型先排除这些记录后，最终 Precision 反而更高。

这 **29,568** 行里，先用 **1,000** 行训练 LR，再请 DeepSeek 判断 **26,568** 行可能的电影，随后随机抽查 **2,000** 行被排除的记录。这五次都通过了抽查。和 Full scan 相比，平均每次少了 **478** 个误报，多漏掉 **11** 部电影，API 省 **80.9%**。此处只计调用费，下面的 break-even 表另计本地 compute。

## 成本统一按 tokens 计算

所有方法都按同一套人民币单价重算。每百万 tokens，主表采用 `input cache hit` ¥0.02、`input cache miss` ¥1、`output` ¥4。每次比较都将方法实际用到的行逐条相加，`input tokens = hit + miss`。以 film Full scan 为例，0 个 hit、17,736,440 个 miss、150,000 个 output 按统一单价折成 **¥18.33644**，调用时段的回执合计 **¥18.45921**。本机复用一份已保存的回答无需再次调用 API；这里的 cache hit 专指 DeepSeek 回执里的 prompt cache hit。[官方中国区单价](https://api-docs.deepseek.com/zh-cn/quick_start/pricing/) · [固定价格与计算口径 · token-price-model.json](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-workplan-no-jev-v1.zip)

另将所有方法同时按固定高峰价 ¥0.04 / ¥2 / ¥8 每百万 tokens 重算。纯 API cost 同时翻倍，纯 API savings 比例相同。加入本地 compute 后，两种时段各自重新选出达到质量要求的最低总成本方法。首轮 221,988 条有 usage 的历史回执逐条核对后均为空闲价，所以首轮原报告中的 API 费用已经符合主表标准。无真实 LLM 回执的受控实验报告 labels 数量和比例。[逐策略 token 用量与两套费用](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/token-payoff.csv) · [两种统一价格下的 break-even](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/break-even-frontier.csv)

在原来的 DBpedia film 实验里，10k 行、1% 电影时，S6 平均省了 **32.1%** 的 API 费，human Precision / Recall 为 **94.8% / 99.0%**。同样 10k 行降到 0.1%，S6 的 API savings 为 **0.0%**。把 1% 的表扩到 50k 行，S6 平均省 **73.0%**。一个便宜的方法还得答得足够好，才算研究里的 payoff。

## 把表固定为 100,000 行，电影越少会怎样？

下面都用本轮同一条 film prompt、同一个 1,000-label NN 方法和同一套 audit。每个占比抽 5 张表，每张表换 5 个 sampler seeds。电影越来越少时，即使只错报少数 non-films，也容易淹没真正的电影。表中同时给出统一价格下的 API savings 和达到两个质量要求的次数。

| 100k film · prevalence | Full Precision | NN Precision | NN Recall | NN API savings | NN 达到 90/90 的次数 |
| --- | --- | --- | --- | --- | --- |
| 0.1% | 9.8% | 9.9% | 100.0% | 0.9% | 0/25 |
| 0.5% | 35.2% | 36.2% | 99.4% | 10.5% | 0/25 |
| 1.0% | 52.4% | 55.3% | 99.2% | 27.3% | 0/25 |
| 5.0% | 85.2% | 89.4% | 99.2% | 77.3% | 5/25 |
| 10.0% | 92.4% | 94.9% | 99.2% | 76.7% | 25/25 |

首轮的 film prompt 明确举出了导演、书、原声专辑等反例，新一轮的统一 prompt 只问主体是否为电影。两轮有 **13,375** 条文字完全相同的 records。在这批记录的 **133** 部电影中，两次都找到了 **133** 部；两次的误报分别是 **2** 和 **94**。两个 Full scan 使用同一模型配置，调用日期不同。因此表的规模或 prevalence 不能单独解释跨轮差异。[同一批 records 的答案和两版 prompt 对照 · film-prompt-overlap.json](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-workplan-no-jev-v1.zip)

## 到底跑了什么

- 对每一个 filter，先让 DeepSeek Flash non-thinking 判断整张表，再用同一份逐条答案重放其他方法。每个方法只为它自己要看的 rows 付费。最后用独立的 dataset human labels 算 Precision 和 Recall。
- J5 完成 **574,866** 个不同的 row/filter 判断。9,000 个 pilot 回答直接复用。本机本轮回执实付 **¥68.43**，同一批 tokens 按统一空闲价为 **¥67.64**。另有 **95** 次请求缺少 usage，保守预留 **¥0.22**。首轮本机回执为 ¥41.08。两轮只计本机任务的独立 DeepSeek response ID；组员另跑的请求不计入这份账。多种策略可以重放同一份回答，因此各策略的模拟费用不能相加当作实际支出。[两轮费用明细](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/experiment-cost-summary.csv)
- 对照包含 Full scan、Random LR、带 audit 的 Random LR、S4 discovery、Hybrid、你的 NN routing、lean audit，以及两种 TAR stopping rules。原始表用 5 个 sampler seeds。新作的 rare tables 每个条件用 5 个 table seeds × 5 个 sampler seeds。受控 H1–H3 的 seeds、训练预算和全量来源见 [DECISIONS](../project-materials/team/DECISIONS.md)。

读表时，**S2 / S3** 都是随机挑例子训练 LR，S3 多一步抽查。**S4** 先去可能有匹配记录的地方找训练例子。**S6** 把可能匹配的记录送给 DeepSeek，并抽查被排除的记录；`S6-random-lean` 用随机训练例子，`S6-lean` 用 NN 找例子。**TAR** 按相关程度分批核查，达到停止条件就交付已找到的匹配记录。`TAR-heuristic` 看到连续三批没有匹配就停；`TAR-target` 用独立抽样设定停止条件，可以给出相对于 DeepSeek 的 Recall certificate。

## 哪些任务能交付

左边的标准要求每次运行在人类参考答案上 Precision 和 Recall 都达到 90%。右边是 TAR 的目标，只要求 human Recall 达到 90%，并额外要求该方法有对 oracle Recall 的 95% certificate，或已查遍全表。表里是达标方法中平均 total cost 最低的一个。金额包含按 ¥5/小时计的本地运行时间以及一次 cold embedding；最后一个数字是相对 Full scan 的节省比例。

| Table | Full scan P / R | Full API | Human P/R ≥ .90 | Human Recall ≥ .90 + oracle certificate |
| --- | --- | --- | --- | --- |
| film1/10k | 94.3% / 99.0% | ¥1.79 | TAR-heuristic · ¥0.12 · 93.4% | TAR-target · ¥0.63 · 65.0% |
| film01/10k | 62.5% / 100.0% | ¥1.79 | 无方法达标 | S1 · ¥1.79 · 0.0% |
| film1/50k | 96.5% / 99.6% | ¥8.97 | TAR-heuristic · ¥0.30 · 96.6% | TAR-target · ¥1.22 · 86.4% |
| J5 / film | 89.4% / 99.3% | ¥18.34 | TAR-heuristic · ¥3.06 · 83.3% | S6-lean · ¥3.80 · 79.3% |
| film · 0.10% human prevalence | 9.8% / 100.0% | ¥12.23 | 无方法达标 | TAR-target · ¥5.89 · 51.8% |
| J5 / organism | 48.1% / 97.1% | ¥18.19 | 无方法达标 | S6-lean · ¥11.23 · 38.3% |
| organism · 0.10% human prevalence | 0.5% / 95.4% | ¥12.30 | 无方法达标 | S1 · ¥12.30 · 0.0% |
| J5 / threat | 5.8% / 96.7% | ¥21.74 | 无方法达标 | TAR-target · ¥18.41 · 15.3% |
| threat · 0.10% human prevalence | 2.0% / 97.0% | ¥13.62 | 无方法达标 | TAR-target · ¥11.67 · 14.3% |
| J5 / toxic | 14.0% / 79.7% | ¥5.39 | 无方法达标 | 无方法达标 |

Full scan 也可能达不到 human target。表中的“无方法达标”覆盖全部实测方法和 seeds。实验后在同一批表上挑出的最低费用描述的是已观察到的条件，部署到新任务时仍需独立验证。[所有 setting、方法、预算和 compute 单价](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/break-even-frontier.csv)

如果实际要求是保住 Full scan 当前的质量，还能省多少钱？下面要求在**每一次**配对测试中，Precision 和 Recall 各自最多比当次 Full scan 低 **1 个百分点**。表里列出符合要求的方法中平均总成本最低的一个，仍含本地 compute。对本身表现较弱的 filter，这个问题衡量能否便宜地复现现有质量。误报是否可以接受，可直接看表中的 Precision。[允许差 0、1、2、5 个百分点的所有比较](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/same-quality-frontier.csv)

| Table | Full P / R | Method (training budget) | Method P / R | Method / Full cost | Saving |
| --- | --- | --- | --- | --- | --- |
| J5 / film | 89.4% / 99.3% | TAR-heuristic | 94.3% / 99.1% | ¥3.06 / ¥18.34 | 83.3% |
| film · 0.10% human prevalence | 9.8% / 100.0% | TAR-heuristic | 16.7% / 100.0% | ¥1.17 / ¥12.23 | 90.4% |
| J5 / organism | 48.1% / 97.1% | S6-lean (1000) | 50.2% / 97.1% | ¥11.23 / ¥18.19 | 38.3% |
| J5 / threat | 5.8% / 96.7% | TAR-target | 6.0% / 96.7% | ¥18.41 / ¥21.74 | 15.3% |
| J5 / toxic | 14.0% / 79.7% | S1 | 14.0% / 79.7% | ¥5.39 / ¥5.39 | 0.0% |

后续 Toxic 专项在 10,000 条开发评论上选定了双阈值 routing，再用 38,642 条单独验证。相对 Full scan 的总成本从 ¥4.17 降到 ¥3.48，省 **16.6%**，10/10 个 seeds 都符合上面的质量要求。把在同一张表上选阈值的开销也算进去，处理全部 49,880 条仍省 **11.4%**。上表记录的是加入双阈值之前的固定候选。[Toxic 独立验证和首次使用成本](toxic-routing-optimization.md)

[按 human matches 数比较总成本](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/cost-by-matches.png)

## Discovery 和 audit 分别做了什么

1. **挑训练例子。** 在 10k 行的受控表上训练，再用另外 56k 条官方 test records 检查 LR 本身。0.1% prevalence、1,000 个 training labels 时，Random 和 S4 的平均 held-out Recall 为 **0.3% 和 13.6%**。20% 时是 **91.7% 和 70.6%**。这是 7 种 filter 定义的平均。另用 14k 条独立 rows 设计 close/far subtypes。[Held-out LR](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/h2-official-test.csv)
2. **看训练集能否预警。** 每次留下整个 predicate 做验证。仅用 prevalence 预测 LR 能否达到 90% Recall，AUC 为 **0.847**。用实际找到的 positives 数和它们附近的已标注样本组成，AUC 为 **0.944**。[H1 结果](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/h1-held-out.csv)
3. **证明已经找够。** 在 500k 行、0.1% film 的理想设定中，若已经找到 500 个 positives，并且抽查没碰到漏掉的电影，一次性随机 audit 至少需要 **26,018** 行，占全表 **5.2%**。实际 S4 在 1,000 个训练例子后、audit 前的平均 Recall 是 **83.9%**，最后平均付费检查了 **100.0%** 的表。这个 5% 左右的数字适用于指定的单次抽查设定。[理想 audit · finite-audit-floor.csv](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-workplan-no-jev-v1.zip) · [实测 S2–S4](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/h3-scale.csv) · [同表 S6/TAR](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/h3-routing-tar.csv)

[Training budget、prevalence 和 LR Recall](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/film-training-heatmap.png)

图里只看 film。左边是 LR 在当前 10k 行表上的 Recall，中间是在 56k 条从未参与选例和训练的记录上测出的 Recall。右边是方法省掉的付费行数，即使当次质量很差也照实显示。三列使用相同的 table seeds 和 sampler seeds。

首轮还把 training budget 从 100 到 5,000 分成 19 档，在 10k 和 50k film 表上比较 Random、NN 与 Query-guided。对应的 LR 分数、DeepSeek 介入前后的质量和 cost curves 可以并排看。[19 档 training budget 与成本](training-budget-grid-report.md) · [LR、routing 和 fallback 各阶段的结果](lr-stage-diagnostics-report.md)

## 同一批数据上，每个选择花了多少

S6-original 是你的原始 NN 方法，先找训练例子，把可能匹配的行交给 DeepSeek，再抽查剩下的行。S6-lean 改了抽查规则。TAR-heuristic 连续三批没找到 positive 即可停止；TAR-target 另取独立 random sample 找 29 个 targets，直到 review 找齐它们。此表是五个 seeds 的均值，API savings 暂未扣本地 compute。

| Table | Strategy | Human P | Human R | Mean paid rows | API saving |
| --- | --- | --- | --- | --- | --- |
| film1/10k | S6-original | 94.8% | 99.0% | 6,804 | 32.1% |
| film1/10k | S6-lean | 94.5% | 99.0% | 6,578 | 34.3% |
| film1/10k | TAR-heuristic | 95.6% | 99.0% | 600 | 94.2% |
| film1/10k | TAR-target | 96.1% | 98.2% | 3,444 | 65.7% |
| film01/10k | S6-original | 62.5% | 100.0% | 10,000 | 0.0% |
| film01/10k | S6-lean | 62.5% | 100.0% | 10,000 | 0.0% |
| film01/10k | TAR-heuristic | 76.9% | 100.0% | 610 | 94.0% |
| film01/10k | TAR-target | 62.5% | 100.0% | 10,000 | 0.0% |
| film1/50k | S6-original | 97.2% | 99.4% | 13,561 | 73.0% |
| film1/50k | S6-lean | 97.3% | 99.4% | 9,451 | 81.3% |
| film1/50k | TAR-heuristic | 97.9% | 99.2% | 1,370 | 97.3% |
| film1/50k | TAR-target | 97.5% | 99.0% | 6,557 | 87.1% |
| J5 / toxic | S6-original | 14.1% | 79.2% | 47,783 | 3.1% |
| J5 / toxic | S6-lean | 14.1% | 79.3% | 48,173 | 2.5% |
| J5 / toxic | TAR-heuristic | 14.0% | 79.7% | 49,880 | 0.0% |
| J5 / toxic | TAR-target | 14.3% | 78.8% | 44,136 | 8.5% |

每个 seed 的 standalone LR、audit 前后质量、training / routing / audit / fallback 费用都能单独查看。TAR 的 random target 样本和后续 review 也分别计费。[各方法明细](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/method-comparison.csv) · [逐次 replay · 实验文件](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-workplan-no-jev-v1.zip)

为了分清哪项改动起作用，另做了一个四组对照。固定 film 150k 的 training rows、routing 和抽查顺序，只换 certificate 公式或检查时间点。沿用原来的比例时间点时，旧公式和 lean 公式分别省 **78.2% / 78.2%**。换用固定条数时间点时，分别省 **80.1% / 80.1%**。[相同抽查顺序的 ablation · lean-audit-ablation.csv](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-workplan-no-jev-v1.zip)

## 新 Full scan 与 public research 对照

| J5 filter | Rows | Human matches | Precision | Recall | 统一单价 API | 回执实付 |
| --- | --- | --- | --- | --- | --- | --- |
| film | 150,000 | 10,714 | 89.4% | 99.3% | ¥18.34 | ¥18.46 |
| organism | 150,000 | 21,428 | 48.1% | 97.1% | ¥18.19 | ¥18.31 |
| toxic | 49,880 | 3,961 | 14.0% | 79.7% | ¥5.39 | ¥5.50 |
| threat | 159,571 | 478 | 5.8% | 96.7% | ¥21.74 | ¥21.87 |
| Refund_not_showing_up | 13,083 | 202 | 94.8% | 81.2% | ¥0.80 | ¥0.87 |
| card_swallowed | 13,083 | 101 | 96.5% | 81.2% | ¥0.77 | ¥0.82 |
| get_disposable_virtual_card | 13,083 | 137 | 57.4% | 56.9% | ¥0.79 | ¥0.85 |
| top_up_by_card_charge | 13,083 | 154 | 36.7% | 77.3% | ¥0.80 | ¥0.87 |
| wrong_exchange_rate_for_cash_withdrawal | 13,083 | 203 | 56.5% | 77.3% | ¥0.82 | ¥0.88 |

原 prompt 在 **574,861 / 574,866** 个 row/filter 上直接得到 yes/no。其余 **5** 个保留了最初的 abstention 或失败记录，再用同一 DeepSeek 模型补查。对非二元回答，补查只强调按眼前文字给出 yes/no，保留原 filter。补查费用 **¥0.00060** 已计入总额。另按所有未答记录分别作最有利和最不利判断，给出原 prompt 的 Precision / Recall 范围。[各 filter 的原始覆盖率、质量范围和补查成本 · primary-response-sensitivity.csv](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-workplan-no-jev-v1.zip)

DBpedia organism 的原始问题写的是 “The primary entity is a living organism.” 我们用 DBpedia 的 animal 和 plant 两类作 reference positives。从 artist、athlete、office holder 三类看，DeepSeek 对 **19,323 / 32,144** 条描述人的记录回答 yes；这些回答在该 reference 下都算 false positive，占 organism 全部 false positives 的 **86.2%**。所以这个任务的结果同时反映了英文问题的含义和 dataset 分类的口径。[逐类 confusion counts · dbpedia-fullscan-by-class.csv](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-workplan-no-jev-v1.zip)

在 Toxic 的 49,880 条评论上，完整 J5 prompt 的 Precision / Recall 是 **14.0% / 79.7%**。48,998 条可唯一匹配到 Civil Comments 原始投票，882 条有多条原始匹配。落在 25% 至 75% 投票区间的评论贡献 **15.6%** 的已匹配 errors。即使没有人投 toxic，仍有 **12,545** 条被模型报为 toxic。一次 human vote share 只能说明标注者之间的分歧；这里无法识别错误的因果来源。[逐投票分组与 A/B/J5 · toxic-vote-bands.csv](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-workplan-no-jev-v1.zip)

Banking77 的五个指定 intents 在官方 held-out test 上，200 / 1,000 个 DeepSeek training labels 的 mean positive-class F1 为 **0.547 / 0.625**，Full DeepSeek 为 **0.733**。Chung 等在 Table 5 报告 77 个 intents 的 Proxy / LLM macro F1 为 0.700 / 0.707，使用 Gemini 和不同 prompt。Toxic 自然表上，同一条 yes/no query 的两类 binary macro F1 为 **0.459 / 0.449**（Random LR，在 200 / 1,000 预算下），Full J5 为 **0.480**。跨模型、跨 filter 或跨抽样的数字仅作 setup 对照。[Banking77 逐 intent](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/banking-holdout.csv) · [Chung 等，Table 5](https://arxiv.org/html/2603.15970v1#S5.T5)

官方 Banking77 test 的 3,080 条中有 6 条文字也出现在 train。去掉这 6 条后，1,000-label proxy / Full DeepSeek 的 mean positive-class F1 为 **0.625 / 0.733**。

## 可复现范围

本机用冻结的 MiniLM 实现了整套对照。原始 S6 的 5 个 film 10k runs 与首轮底稿在四个 confusion counts、付费行数和 API cost 上逐一吻合。本轮未运行 Jev。API 费用按回执和中国区价目计算，机器费用是单价情景，结论适用于这里的 predicates、模型和 tables。[核验清单 · verification.json](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-workplan-no-jev-v1.zip) · [历史费用与证据](workplan/B1.md) · [本地 J4c 核对](workplan/J4c-local.md)

随后已取得 Kai 的仓库源码和 J4c、J5、J6 报告，核对了 Jev 的十个 filters，并复现了 J6 中 S3 可能重复计数的情况。两边逐行对齐仍需共享数据包。[Kai 的实验结果和合并条件](../project-materials/team/kai-experiment-review.md)
