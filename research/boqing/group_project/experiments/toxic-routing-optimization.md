# Toxic Conversations 上的双阈值 routing

在 38,642 条未参与选阈值的评论上，让小模型同时处理低分和高分评论、把中间分数交给 DeepSeek，并对两端进行 audit，平均每次查询的总成本从 **¥4.17 降到 ¥3.48，省 16.6%**。按人工 reference labels 计算，Precision 从 **13.96% 变为 13.92%**，Recall 从 **80.39% 升至 81.50%**。同一批评论上更换 10 个 seeds，每次都满足两个指标各自最多比 Full scan 低 1 个百分点的标准。所有结果来自已有 J5 回答的离线 replay，新增 API 调用为 0。[逐次验证结果 · holdout-runs.csv](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-toxic-routing-j5-v1.zip)

## 改了哪一步

原方法用 NN 选 1,000 条评论，让 DeepSeek 提供 training labels，再训练同一个 LR proxy。原阈值为 0.030，分数超过或等于它的评论几乎全部交给 DeepSeek。新的规则使用两个 LR score 阈值。

| LR score | 先怎样处理 |
| --- | --- |
| 低于 0.095 | 小模型先判为 `no` |
| 0.095 至低于 0.750 | 交给 DeepSeek |
| 0.750 或更高 | 小模型先判为 `yes` |

对自动判为 `yes` 和 `no` 的两组分别随机抽查，已检查的评论采用 DeepSeek 的答案。沿用项目的分批 audit 和有限总体置信界，两个组、多个检查时间点合计分配 5% 的错误概率。只有相对 DeepSeek 的 Precision 和 Recall 下界都达到 90% 才能提前停止，否则继续付费检查。人工 reference labels 用于开发时选择运行规则和最后的质量评估。每次查询中的选例、训练、routing、audit 只接触当次已付费的 DeepSeek labels。[实验约定 D-221](../project-materials/team/DECISIONS.md) · [实现](workplan/toxic_routing.py)

## 同一批验证评论上的对照

先用原先已划定的 10,000 条开发评论、5 个 seeds 选择阈值，锁定选择后再运行 38,642 条验证评论。两组的文本 hash 完全分开。排除的 1,238 条是较早 pilot 或人工查看过的例子。历史 prompt B 的数据文件只提供划分和文本 hash，本轮所有策略使用相同的 J5 prompt 和逐行 token 回执。每个验证 seed 在自己的查询表内购买相同的 1,000 个 training labels，费用已计入。[冻结选择 · locked-choices.json](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-toxic-routing-j5-v1.zip) · [完整开发集搜索 · dev10k-summary.csv](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-toxic-routing-j5-v1.zip)

| 方法 | DeepSeek 行数 | Precision | Recall | API cost | 总成本 | 符合 1 个百分点要求 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full scan | 38,642 | 13.96% | 80.39% | ¥4.17 | ¥4.17 | 10/10 |
| 原单阈值 0.030 | 37,418 | 14.05% | 79.99% | ¥4.08 | ¥4.35 | 10/10 |
| 开发集选出的单阈值 0.065 | 35,081 | 14.28% | 78.93% | ¥3.87 | ¥4.14 | 3/10 |
| 双阈值 0.095 / 0.750 | **29,522** | **13.92%** | **81.50%** | **¥3.21** | **¥3.48** | **10/10** |

总成本含固定 token 单价、以 ¥5/小时计的本地选例、训练、打分、audit 计算和首次生成 embeddings 的费用。不同大小的子表按全量实测 embedding 时间依行数分摊。每个 seed 的每条评论只计费一次。表内以 10 个 seeds 的均值展示，质量要求逐个 seed 检查。[验证汇总](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/toxic-holdout-summary.csv) · [统一价格口径 · token-price-model.json](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-workplan-no-jev-v1.zip)

平均 29,522 次调用中，1,000 次用于训练，25,922 次用于复核中间分数，2,600 次用于 audit。最终约 4,461 条自动保留、4,660 条自动排除。10 次都通过 audit。虽然 Recall 提高，仍有原来找对的评论被漏掉。平均每次少找回 68 条原先命中的真实 toxic 评论，同时找回 102 条原先漏掉的，净增加约 **34 条 true positives**；另增加约 **274 条 false positives**。人工参考下的 Precision 仍只有约 14%。

把同一条评论在各个方法和 seeds 下的结果一起重抽 2,000 次，双阈值相对 Full scan 的平均 Precision 差异 95% 区间为 **−0.14 至 +0.04** 个百分点，Recall 差异为 **+0.60 至 +1.65** 个百分点。区间针对这批评论及已训练的模型。放宽开发目标到 2 个百分点所选的另一组阈值 0.170 / 0.750 虽把中间送审量降至 21,695 条，平均 audit 却增到 12,954 条，最终总成本只省约 1.0%。[配对区间](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/toxic-paired-intervals.csv) · [各设置和阶段的费用](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/toxic-holdout-summary.csv)

[验证集上各策略交给 DeepSeek 的评论数，以及 Precision、Recall 相对 Full scan 的变化](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/toxic-holdout-routing.png)

## 第一次做这个查询是否划算

| 使用场景 | 方法成本 | Full scan | 结果 |
| --- | ---: | ---: | --- |
| 阈值已选好，处理 38,642 条验证评论 | ¥3.48 | ¥4.17 | 每批平均省 16.6% |
| 从零处理现有 49,880 条。先在其中 10,000 条全扫并选阈值，其余验证评论用冻结策略，历史 pilot 的 1,238 条直接全扫 | ¥4.78 | ¥5.39 | 整张表省 11.4%，Precision 13.92%、Recall 80.56%，10/10 达标 |
| 10,000 条开发样本需要在业务表之外另行准备，且只处理一批同样规模的验证评论 | ¥4.64 | ¥4.17 | 按实测均值，处理第二批同规模、同样表现的数据后摊平开发费用 |

开发开销估算约 **¥1.16**，含一次 10,000 行 Full scan、一次开发集 embedding 和整组本地参数搜索。开发时用的是数据集自带的人工参考答案，需要重新雇人标注的费用另计。作为复核，直接把冻结阈值应用到全部 49,880 条，5 个项目 seeds 的总成本从 ¥5.39 到 ¥4.45，省 17.5%；这张表包含开发评论，独立验证采用上节的 38,642 条。[开发开销 · development-cost.json](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-toxic-routing-j5-v1.zip) · [三种成本场景 · cost-scenarios.json](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-toxic-routing-j5-v1.zip) · [一次完成整表的逐次成本](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/toxic-first-use.csv)

## 复核

全量表上原 0.030 策略在 5 个 seeds 的 TP、FP、FN，各阶段付费行数及统一 API cost 与上轮底稿逐项吻合。独立核验从保存的逐行 mask 重算了验证集和全表共 75 个运行的费用和质量。此前各实验已经使用过这个 dataset，本轮隔离的是阈值选择和验证评论。迁移到其他平台或其他 toxicity 定义需要单独验证。[核验结果 · verification.json](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-toxic-routing-j5-v1.zip) · [验证程序](workplan/toxic_routing_check.py) · [矢量图 · holdout-routing.pdf](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-toxic-routing-j5-v1.zip)
