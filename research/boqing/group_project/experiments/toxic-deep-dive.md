# Toxic Conversations 的 cost payoff

**DeepSeek 把 18,995 条评论判为 toxic，其中 3,371 条符合 dataset 的人工标准。** 这个分歧发生在 Full scan，早于挑选 training examples。它同时影响 NN 能找到什么、LR 能学到什么，以及 audit 通过意味着什么。

## 1. 哪些评论让模型和人意见不同？

Civil Comments 的 toxicity score 是一条评论收到的 toxic 票占比。MTEB 把得票至少 50% 的评论标为 yes。我们将 49,880 条 query comments 按完整原文匹配到投票记录。48,998 条能唯一匹配，重算的 48,998 个 binary labels 均与 MTEB 一致。另有 882 条原文对应多条投票记录，它们计入全部 quality 和 cost 指标，只在投票分析中排除。[原始投票定义](https://www.tensorflow.org/datasets/catalog/civil_comments) · [MTEB 转换脚本](https://huggingface.co/datasets/mteb/toxic_conversations_50k/resolve/3969dd5d574dfe3a2427e3a544b64ee8dcaf9936/prepare.py) · [匹配记录 · vote-provenance.json](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-toxic-deep-dive-v1.zip)

| 人工 toxic 票占比 | 评论数 | DeepSeek 说 yes | 占这组的比例 |
|---|---:|---:|---:|
| 0% | 34,317 | 9,093 | 26.50% |
| 高于 0%、低于 25% | 7,325 | 3,788 | 51.71% |
| 25% 至低于 50% | 3,473 | 2,502 | 72.04% |
| 50% 至低于 75% | 2,857 | 2,367 | 82.85% |
| 75% 至 100% | 1,026 | 929 | 90.55% |

在能唯一匹配的 15,383 个 false positives 中，**59.1% 连一张 toxic 票都没收到**。反方向也有分歧。97 条收到了至少 75% toxic 票的评论被 DeepSeek 判为 no，其中 19 条收到全票。这里的投票反映参与这条评论标注的人的判断。[七档原始计数 · vote-bands.csv](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-toxic-deep-dive-v1.zip)

两条真实评论可以让这些数字更直观。下表是原意转述。每个投票区间内的例子按固定 hash 取样。

逐条示例保存在本地。本文保留实验条件、汇总指标和错误分析。

原始标注还记录了 insult。在 dataset 判为 no 的 45,115 条唯一匹配评论中，只要有人投过 insult，DeepSeek 判 yes 的比例是 62.5%（5,344 / 8,554）。没有人投 insult 时，这个比例仍有 27.5%（10,039 / 36,561）。这提示带攻击性的措辞值得单独分析。本次只测了一种 prompt，无法从关联推断每次判断的原因。原文与 row IDs（本地底稿） · [各项人工标注计数 · reference-negative-attributes.csv](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-toxic-deep-dive-v1.zip)

## 2. 当 toxic 评论变 rare，NN 找到了什么？

先看 Full scan。三组 query 中，DeepSeek 都把约 34% 的 dataset negatives 判成了 yes。随着实际 toxic 评论变少，这些 false positives 淹没了找对的结果。三个 query pools 共享来源，不能视为三次独立复现。

| Query pool | Dataset positives | DeepSeek 找对 / 多报 | Precision | Recall |
|---|---:|---:|---:|---:|
| 自然比例 7.94%，49,880 条 | 3,961 | 3,371 / 15,624 | 17.75% | 85.10% |
| 1%，40,000 条 | 400 | 337 / 13,472 | 2.44% | 84.25% |
| 0.1%，40,000 条 | 40 | 35 / 13,589 | 0.26% | 87.50% |

NN 从 DeepSeek 判为 yes 的例子出发，去找文本相似的评论。每次选 1,000 条给 DeepSeek 标注，下面是 5 个 paired seeds 的平均值。最后一列是前两种判断在同一条评论上都说 yes 的数量。

| Query pool | 选例方法 | DeepSeek 说 yes | Dataset 判 yes | 两者都判 yes |
|---|---|---:|---:|---:|
| 自然比例 | Random | 385.8 | 74.4 | 63.6 |
| 自然比例 | NN | 465.8 | 81.4 | 71.6 |
| 0.1% | Random | 343.6 | 0.4 | 0.2 |
| 0.1% | NN | 409.4 | 1.0 | 0.8 |

在自然比例下，从 Random 换到 NN 平均多得 80 个 DeepSeek yes，其中只有 8 个是双方都认可的净增量。到了 0.1%，NN 每轮平均得到 409.4 个 DeepSeek yes，但逐个 seed 看，只有 0 或 1 个同时符合 dataset 标准。[全部 60 次选例记录 · training-examples.csv](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-toxic-deep-dive-v1.zip)

### 固定选中的评论，只更换 training labels

为了看 training labels 有没有影响，我对自然比例下的每个 seed 固定相同的 1,000 条评论、MiniLM embeddings、LR 设置及 0.5 decision threshold，只替换 DeepSeek 或 dataset 提供的 labels。用既有的 20,000 条 evaluation comments 计分，其中 1,649 条是 dataset positives，且与训练池没有重复文本。下表是 LR 独立预测时 5 个 seeds 的平均值。

| 选例方法 | Training labels | Precision | Recall | F1 |
|---|---|---:|---:|---:|
| Random | DeepSeek | 15.02% | 76.76% | 25.12% |
| Random | Dataset | 25.54% | 40.00% | 31.11% |
| NN | DeepSeek | 16.02% | 72.08% | 26.21% |
| NN | Dataset | 24.68% | 44.48% | 31.72% |

同样一批 NN examples，换上人工标准后，LR 的 Precision 和 F1 提升，同时漏掉更多 positives。这个 A/B 说明 training labels 会改变判断，但只换 labels 仍离 90% Precision / 90% Recall 很远。这里用历史 dataset labels 做诊断，没有模拟实际人工标注费用。[逐 seed 对照 · paired-training-labels.csv](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-toxic-deep-dive-v1.zip)

## 3. 账单花在哪儿？audit 能保证什么？

在自然比例的 49,880 条上，Full DeepSeek scan 的用量折算为 **¥8.54**。固定 1,000 条 training examples、同一个 LR 和 audit，仅调整 routing threshold。未标注评论的 LR score 低于 threshold 时先判 no，其余送 DeepSeek。下表的行数与费用取 5 个 seeds × 20 次 audit 的平均值，Precision 和 Recall 均按 dataset labels 计。每个配置都复用同一批真实回答。

| Routing threshold | 交给 DeepSeek 的 routing 行数 | Audit 行数 | API cost | 比 Full scan 省 | Precision | Recall |
|---|---:|---:|---:|---:|---:|---:|
| 0.03（默认） | 46,051 | 142 | ¥8.13 | 4.78% | 17.89% | 84.64% |
| 0.10 | 39,302 | 878 | ¥7.16 | 16.12% | 18.44% | 82.60% |
| 0.30 | 26,658 | 22,222 | ¥8.54 | 0% | 17.75% | 85.10% |
| 0.50 | 17,924 | 30,956 | ¥8.54 | 0% | 17.75% | 85.10% |

默认设置花在 routing 的是 ¥7.91，占 ¥8.13 的 97.3%。把 threshold 提到 0.10，API cost 下降，Recall 也下降。继续提高到 0.30 和 0.50 后，audit 查遍了剩余评论，所有行都已付费。前两档各有 100/100 次 audit 通过与 DeepSeek 的一致性检查，但按 dataset 评估，四档各有 0/100 次同时达成 90% Precision 和 90% Recall。[分阶段费用与 400 次 replay · routing-replays.csv](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-toxic-deep-dive-v1.zip)

这也给出了现有方法的 **Recall 上限**。LR 只能提前判 no，最终的每个 yes 都必须得到 DeepSeek 的 yes。DeepSeek 在 3,961 条 dataset positives 中只认出 3,371 条，所以即使 routing 完全保留它认出的结果，Recall 最高也只有 **85.10%**。在这个 query pool 和 prompt 下，无论如何调整选例和 routing threshold，这套策略都达不到 90% Recall。费用可以降，但当前实验没有得到达到目标质量的 cost payoff。

[人工投票分布中的 DeepSeek yes rate，以及四个 routing thresholds 的 API cost · toxic-deep-dive.png](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-toxic-deep-dive-v1.zip)

本次额外分析新增 DeepSeek 请求和 API 支出均为零。表中金额来自历史 token usage，计入每行的重试，不含 local compute。固定的默认设置和新做的 threshold 对照分别用于复现与诊断。原始投票数据版本、匹配脚本和分析数据可用于复核。[Google 原始数据版本](https://huggingface.co/datasets/google/civil_comments/tree/f2970eb3a55777454c94069077cc8d9b5866312d/data) · [投票匹配脚本](toxic_vote_match.py) · [离线分析脚本](toxic_deep_dive.py) · [汇总数据 · summary.json](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-toxic-deep-dive-v1.zip) · [矢量图 · toxic-deep-dive.pdf](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-toxic-deep-dive-v1.zip)
