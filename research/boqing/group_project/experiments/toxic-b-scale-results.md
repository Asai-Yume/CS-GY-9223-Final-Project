# 扩到 49,880 条后，Toxic proxy 能省多少钱？

**大样本支持约 14% 的 API savings，也改变了对上轮结果的解释。** 在 1,200 条上省 14.66% 的那套 Query-guided 设置，到新的 10,000 条和另外的 38,642 条上都省了 0%。用 10,000 条重新选择设置后，Query-guided 在独立验证中省 14.09%，简单的 Random 也省 13.84%。

## 先选设置，再看新评论

沿用同一个 DeepSeek Flash non-thinking 模型、同一版 B prompt、相同的 LR 和四种选例方法。49,880 条均为去重后的真实评论。复用上轮 1,200 个 B 回答，又标注了 48,680 条。选择和验证按下面的方式进行。

| 数据用途 | 评论数 | 人工标为 toxic | Full B 找对 | Full B 误报 | Full B 的 Precision / Recall | Full B API cost |
|---|---:|---:|---:|---:|---:|---:|
| 上轮 pilot | 1,200 | 113 | 80 | 217 | 26.94% / 70.80% | ¥0.2463 |
| 本轮选择设置 | 10,000 | 783 | 553 | 1,854 | 22.97% / 70.63% | ¥2.0402 |
| 独立验证 | 38,642 | 3,044 | 2,186 | 7,219 | 23.24% / 71.81% | ¥7.8853 |
| 全部去重评论 | 49,880 | 3,961 | 2,820 | 9,301 | 23.27% / 71.19% | ¥10.1795 |

前三组没有重复评论。另有 38 条在早期报告中展示过的案例，计入全量，排除在选设置和独立验证之外。10,000 条上测了原有的 1,008 个配置，从中锁定选例方法、训练预算、routing threshold 和 audit 目标。进入验证集后用锁定的规则在该 query 上重新选训练行并拟合 LR。5 个 training seeds 各做 20 次 audit。人工 labels 用于选择阶段的比较及事后计分，训练和 audit 时查询的都是 B。[预先固定的设计 · plan.json](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-toxic-b-scale-v1.zip) · [只在 10,000 条上选出的配置 · development-choices.json](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-toxic-b-scale-v1.zip)

## 38,642 条独立验证上的结果

这里比较在 10,000 条上针对同一侧重点选出的配置，即相对 Full B，人工 Precision 和 Recall 各允许下降最多 **2 个百分点**。“范围内的 seeds”是在新的 38,642 条上实际重新检查的。误报、漏报变化均相对同批 Full B，条数按运行均值取整。

| 方法 | API cost | 省下的钱 | API savings | Precision | Recall | 少误报 | 多漏掉 | 范围内的 seeds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Full B | ¥7.89 | — | — | 23.24% | 71.81% | — | — | — |
| Random | ¥6.79 | ¥1.09 | 13.84% | 23.72% | 70.61% | 305 | 37 | 5/5 |
| NN | ¥6.74 | ¥1.14 | 14.52% | 23.82% | 70.30% | 372 | 46 | 5/5 |
| Cluster-bandit | ¥6.65 | ¥1.24 | 15.71% | 23.82% | 70.17% | 386 | 50 | 3/5 |
| Query-guided | ¥6.77 | ¥1.11 | 14.09% | 23.77% | 70.48% | 338 | 41 | 5/5 |

NN 相比 Random 在这 38,642 条上再省约 ¥0.05，同时平均再多漏约 9 条。这是两套完整执行配置的差别，配置中还包含各自的 audit 设置。Cluster-bandit 的平均节省最高，最差一次训练抽样的 Recall 下降约 2.20 个百分点。

接受更多漏报可以继续降低费用。以 Random 为例，10,000 条上按 5 个百分点选的配置，在验证集上省 **30.41%**，相对 Full B 平均多漏 **139 条**，5 个 seeds 中有 4 个落在这个范围内。按 2 个百分点选的 Random 配置则多漏约 37 条。[各档实际质量、费用与 seed 表现](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/toxic-prompt-b-transfer.csv)

## 为什么 pilot 里最亮眼的结果会消失？

上轮 Query-guided 用 750 条训练，routing threshold 为 0.30，audit 目标为 0.80。它在 1,200 条中平均调用 DeepSeek 约 1,026 次，省 14.66%。同一套配置在新 10,000 条上平均因训练付费 750 条，因 routing 付费 3,792 条，因 audit 又付费 5,458 条，100/100 次最终都查遍全表。在 38,642 条上，三个阶段平均分别查了 750、17,444、20,448 条，也覆盖全表。

在 10,000 条上重新选出的 Query-guided 设置使用 1,000 条训练，routing threshold 为 0.05，audit 目标为 0.70。它在 38,642 条上平均只需再 audit 293 条，最终约 33,074 条交给 DeepSeek。这解释了上表为何又出现 14.09% 的节省。audit 目标指对 Full B 回答的一致性要求，表里的 Precision / Recall 均按人工 labels 计算。

[小样本设置与大样本设置在独立验证上的表现 · scale-transfer.png](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-toxic-b-scale-v1.zip)

## 全量与 rare positives

把相同的 10,000 条所选配置应用到全部 49,880 条上，Random、NN、Cluster-bandit、Query-guided 的 API savings 分别为 **13.37%、15.96%、15.07%、12.09%**。以 NN 为例，账单从 **¥10.18 降到 ¥8.56**，Precision 从 23.27% 到 23.89%，Recall 从 71.19% 到 69.61%。平均少误报约 518 条，多漏约 63 条。全量包含选择与验证数据，所以方法能否推广主要看上面的独立验证。

我们还在两个 40,000 条的受控 query 上复测。下面固定使用同一个 NN 配置，两组均复用全量扫描中对应评论的 B 回答。

| 人工 positive 比例 | 人工 positives | Full B 找对 / 误报 | NN 平均找对 / 误报 | Full B → NN API cost | NN savings | 两点范围内的 seeds |
|---|---:|---|---|---:|---:|---:|
| 1% | 400 | 280 / 8,014 | 274.28 / 7,606.93 | ¥8.16 → ¥6.86 | 15.97% | 5/5 |
| 0.1% | 40 | 28 / 8,076 | 27.54 / 7,676.47 | ¥8.16 → ¥6.97 | 14.67% | 3/5 |

0.1% 这一组仍然能省钱，同时有两个限制。其一，只有 40 条人工 positives，某次运行多漏 1 条就让 Recall 下降 2.5 个百分点。其二，Full B 自己报出的 8,104 条中只有 28 条符合人工标准，Precision 约 0.35%。NN 过滤一部分评论后，Precision 约 0.36%。这些受控 query 与全量共享评论，不能将费用或样本数累加。[同批 Full B 和历史 Full A 的逐组指标 · full-baselines.csv](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-toxic-b-scale-v1.zip)

本轮新增 API usage 约 **¥9.9332**，全量 Full B 的 ¥10.1795 包含此前已支付的 ¥0.2463。新增 48,682 次请求中，一条评论两次未返回有效 yes/no，按预设规则明确标出原文边界后得到答案，三次用量全部计入。所有策略费用均按真实逐条 usage 回放，训练、routing、audit、fallback 每条只计一次。费用表衡量 API，local compute 另计，单独上线时的 cache 命中率也会影响账单。[扫描账目 · scan-summary.json](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-toxic-b-scale-v1.zip) · [独立逐条核验 · scan-verification.json](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-toxic-b-scale-v1.zip) · [策略验证 · policy-verification.json](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-toxic-b-scale-v1.zip) · [矢量图 · scale-transfer.pdf](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-toxic-b-scale-v1.zip)
