# Toxic Conversations 新 prompt 下的 proxy payoff

在同一批 1,200 条评论上，Full DeepSeek B scan 的 API cost 是 **¥0.2463**，对人工 labels 的 **Precision 为 26.94%，Recall 为 70.80%**。113 条人工标为 toxic 的评论中，它找对了 80 条、漏掉 33 条，另外误报 217 条。本次用这个结果作对照，直接衡量少花多少钱、少找回多少条。原始回答和费用来自上轮 [prompt A/B](toxic-prompt-ab.md)。

## 接受多大的质量变化，能换来多少节省？

表内是本次测过的配置中，包含 audit 后可以取得的最高平均 API savings。每个方法都用 5 个相同的 training seeds，每个 seed 做 20 次 audit。一个配置入表的条件是 **5 个 seeds 各自的平均 Precision 和 Recall 都在允许范围内**。例如“最多下降 2 个百分点”要求 Precision 至少为 24.94%、Recall 至少为 68.80%。两项中的任何一项都可以高于 Full B。不同列可以选中不同的 training budget、routing 和 audit 设置。

| 训练 LR 的选例方法 | 两项都持平或更好 | 最多下降 1 个百分点 | 最多下降 2 个百分点 | 最多下降 5 个百分点 | 2 点那档的 API cost |
|---|---:|---:|---:|---:|---:|
| Random | 0.00% | 4.82% | 8.85% | 12.29% | ¥0.2245 |
| NN | 5.43% | 7.57% | 11.85% | 18.38% | ¥0.2171 |
| Cluster-bandit | 2.64% | 8.65% | 9.27% | 21.83% | ¥0.2235 |
| Query-guided | 5.42% | 10.19% | 14.66% | 28.15% | ¥0.2102 |

- **希望保持 Full B 的质量。** NN 用 750 条训练，routing threshold 为 0.03，audit 目标为 0.70。它和 Full B 都找到了 80 条人工 positives，平均误报从 217 降到 214.02，省 **¥0.0134（5.43%）**。5 个 seeds 的 API savings 为 4.12%–6.56%。这里的持平是这一批评论上的观察。
- **接受最多 2 个百分点的下降。** Query-guided 用 750 条训练，剩余 450 条中平均有 174.20 条经 routing、101.66 条经 audit 交给 DeepSeek。它平均少付约 174 条的费用，账单降到 **¥0.2102，省 ¥0.0361（14.66%）**。Precision 为 **28.14%**，Recall 为 **69.45%**。换成条数，和 Full B 比平均多漏 1.52 条，同时少误报 16.46 条。
- **接受最多 5 个百分点的下降。** Query-guided 用 750 条训练，交给 LR 直接判剩余评论，再 audit 平均 116.35 条。它花 **¥0.1770，省 28.15%**，Precision 为 **25.29%**，Recall 为 **69.95%**。即使这两个总体均值也落在“2 个百分点”的范围内，单看 seed 时只有 2/5 满足较窄范围，因此表中把它列在 5 点这档。[每个选中配置、费用和 seed 范围 · seed-stability.csv](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-toxic-prompt-b-payoff-v1.zip)

## 为什么同一种方法有时几乎省不到钱？

固定预算 200、使用同一个 LR，只改变 routing threshold 和 audit。以 NN 为例，threshold 0.20 会先把较多评论判为 no。audit 需要从这些暂时跳过的评论中抽查，才能估计漏掉了多少 DeepSeek 会判 yes 的评论。

| NN 执行方式 | 平均付费行数 | API savings | 对人工的 Precision | 对人工的 Recall |
|---|---:|---:|---:|---:|
| Routing 0.20，直接返回 | 705 | 41.01% | 29.03% | 56.46% |
| Routing 0.20，加 80% audit | 1,199 | 0.07% | 26.94% | 70.78% |
| Routing 0.10，加同样的 80% audit | 1,068 | 10.93% | 27.56% | 68.33% |

80% 是 audit 对相对 Full B 的 Precision / Recall 设定的下限。人工 labels 只参与事后评分。0.20 这一档平均抽查 494 条，100 次中有 99 次查遍全部 1,200 条。调为 0.10 后，最初交给 DeepSeek 的条数更多，但平均只需再抽查 154 条，合计费用反而更低。

在实验预先选定的同一配置（200 条训练、routing 0.20、audit 80%）下，Random、NN、Cluster-bandit、Query-guided 分别省 **1.04%、0.07%、1.04%、0.00%**。在历史默认配置（1,000 条训练、routing 0.03、audit 90%）下，四者分别省 **1.25%、2.65%、1.67%、2.06%**。上表的较高 savings 来自同时选择适合的预算与执行方式。[完整配置结果 · policies.csv](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-toxic-prompt-b-payoff-v1.zip)

[相对 Full B 可容忍的质量损失与 API savings，以及 NN 在不同 audit 设置的费用表现 · cost-quality.png](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-toxic-prompt-b-payoff-v1.zip)

## 这些数字如何使用

- **方法。** 四种选例方法共享最初 100 条随机评论，均用 B 的实际 yes/no 训练同一种 LR。Random 随机抽取。NN 围绕已发现的 B positives 找相似文本。Cluster-bandit 优先抽取较容易找到 B positives 的分组。Query-guided 用 8 条预写的 toxicity 和易混淆描述检索候选。各方法均评估直接使用 LR、单向 routing，以及加 audit 后的结果。预算覆盖 100 至 1,000 的 7 档，routing threshold 覆盖 0.03 至 0.50 的 8 档。[配置、检索描述和比较规则 · plan.json](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-toxic-prompt-b-payoff-v1.zip)
- **费用。** 只给每种策略实际会查询的行计费，training、routing、audit 和 fallback 去重，按 B 的真实 token usage 和 cache 命中折算。本轮新增 API 支出为 **¥0**。表内是 API savings。以 2 点那档的 Query-guided 为例，每 1,200 条省下的 **¥0.0361** 是它能覆盖额外本地成本的上限。本机重新生成这批 embeddings 实测约 7.42 秒，含模型加载。计算资源和撰写检索描述的人工成本没有定价。[用量与本地耗时 · summary.json](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-toxic-prompt-b-payoff-v1.zip)
- **适用范围。** 这是在同一批已经评分的评论上回看哪些配置划算。5 个 seeds 变换训练样本，20 次 audit 变换抽查行，两者均复用这个 query pool。另用与训练文本独立的 20,000 条评论复查了 LR 单独预测的效果。最终 routing 的 payoff 只在这 1,200 条上测量，较大 query 的 setup cost 占比可能不同。[独立评估上的 LR 指标 · models.csv](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-toxic-prompt-b-payoff-v1.zip) · 逐次运行数据（本地底稿） · [可导出的图 · cost-quality.pdf](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-toxic-prompt-b-payoff-v1.zip)
