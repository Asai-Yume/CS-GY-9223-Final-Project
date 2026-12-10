# Sampling comparison：详细数据

这份明细从冻结的 results / row-level scores 导出，没有重新训练或调用 API。

**两个 populations 分开：**下文 quality 全部来自新的20,000条 official-test records，含200条 reference films、19,800条 non-films。Training examples 来自旧10k pool。CSV 中 `dev_` 开头的 cost / audit 字段属于旧10k query，不属于新20k。

相同 LR、C=10、threshold=.5；每个 budget / method 有5个 seeds（11、23、37、53、71）。Seed 是随机选择过程的编号，各次使用同一批 test data；不是5个独立 datasets。AI variants 共用同一组 AI100，只有后续补充和 audit 的随机性不同。

## 1. 字段怎么看

- Training yes：所选 training examples 中 DeepSeek 判 yes 的数量，不能与 test 找到的电影混为一谈。
- TP：正确找到的 reference films；FN：漏掉的 reference films；每次 TP + FN = 200。
- FP：把 reference non-films 当电影报出；TN：正确排除的 non-films；每次 FP + TN = 19,800。
- Precision = TP / (TP + FP)；recall = TP / 200；F1 = 2TP / (2TP + FP + FN)。
- 原表的 precision / recall / F1 是逐次算好后再取 mean，未把5次 predictions 合在一起计分。Mean counts 出现小数是平均次数，不是半条 record。

## 2. Budget1000：5次平均及范围

| Method | Training yes range | Mean TP | Mean FP | Mean FN | Mean precision | Mean recall | Precision range | Recall range |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| Random | 7–10 | 137.4 | 45.8 | 62.6 | 75.68% | 68.70% | 71.15%–82.50% | 49.50%–79.00% |
| NN | 85–90 | 185.2 | 59.0 | 14.8 | 75.85% | 92.60% | 75.00%–76.76% | 92.50%–93.00% |
| Cluster-bandit | 94–95 | 191.6 | 101.0 | 8.4 | 65.49% | 95.80% | 64.65%–66.09% | 95.50%–96.50% |
| Query-guided | 95–95 | 184.0 | 58.0 | 16.0 | 76.04% | 92.00% | 75.41%–76.89% | 91.50%–92.50% |
| AI100 + Random | 39–42 | 182.6 | 72.6 | 17.4 | 71.57% | 91.30% | 69.08%–73.23% | 89.00%–93.50% |
| AI100 + NN | 91–91 | 189.0 | 56.4 | 11.0 | 77.02% | 94.50% | 76.61%–77.69% | 94.00%–95.00% |

AI100 + Random 在此 budget 表示 AI挑100条、Random补900条；AI100 + NN 同理。Range 是5次的 observed min/max，不是 confidence interval。

## 3. Budget1000：全部30次整数计数

### Random

| Seed | Training yes | TP 找到 | FP 误报 | FN 漏掉 | TN 排除 | Precision | Recall | F1 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 11 | 9 | 158 | 49 | 42 | 19751 | 76.33% | 79.00% | 77.64% |
| 23 | 9 | 150 | 58 | 50 | 19742 | 72.12% | 75.00% | 73.53% |
| 37 | 7 | 132 | 41 | 68 | 19759 | 76.30% | 66.00% | 70.78% |
| 53 | 7 | 99 | 21 | 101 | 19779 | 82.50% | 49.50% | 61.88% |
| 71 | 10 | 148 | 60 | 52 | 19740 | 71.15% | 74.00% | 72.55% |

### NN

| Seed | Training yes | TP 找到 | FP 误报 | FN 漏掉 | TN 排除 | Precision | Recall | F1 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 11 | 85 | 185 | 56 | 15 | 19744 | 76.76% | 92.50% | 83.90% |
| 23 | 88 | 185 | 59 | 15 | 19741 | 75.82% | 92.50% | 83.33% |
| 37 | 90 | 186 | 62 | 14 | 19738 | 75.00% | 93.00% | 83.04% |
| 53 | 89 | 185 | 60 | 15 | 19740 | 75.51% | 92.50% | 83.15% |
| 71 | 88 | 185 | 58 | 15 | 19742 | 76.13% | 92.50% | 83.52% |

### Cluster-bandit

| Seed | Training yes | TP 找到 | FP 误报 | FN 漏掉 | TN 排除 | Precision | Recall | F1 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 11 | 94 | 193 | 104 | 7 | 19696 | 64.98% | 96.50% | 77.67% |
| 23 | 94 | 191 | 99 | 9 | 19701 | 65.86% | 95.50% | 77.96% |
| 37 | 94 | 191 | 99 | 9 | 19701 | 65.86% | 95.50% | 77.96% |
| 53 | 94 | 192 | 105 | 8 | 19695 | 64.65% | 96.00% | 77.26% |
| 71 | 95 | 191 | 98 | 9 | 19702 | 66.09% | 95.50% | 78.12% |

### Query-guided

| Seed | Training yes | TP 找到 | FP 误报 | FN 漏掉 | TN 排除 | Precision | Recall | F1 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 11 | 95 | 183 | 55 | 17 | 19745 | 76.89% | 91.50% | 83.56% |
| 23 | 95 | 185 | 57 | 15 | 19743 | 76.45% | 92.50% | 83.71% |
| 37 | 95 | 184 | 60 | 16 | 19740 | 75.41% | 92.00% | 82.88% |
| 53 | 95 | 184 | 60 | 16 | 19740 | 75.41% | 92.00% | 82.88% |
| 71 | 95 | 184 | 58 | 16 | 19742 | 76.03% | 92.00% | 83.26% |

### AI100 + Random

| Seed | Training yes | TP 找到 | FP 误报 | FN 漏掉 | TN 排除 | Precision | Recall | F1 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 11 | 39 | 178 | 70 | 22 | 19730 | 71.77% | 89.00% | 79.46% |
| 23 | 39 | 181 | 70 | 19 | 19730 | 72.11% | 90.50% | 80.27% |
| 37 | 42 | 186 | 68 | 14 | 19732 | 73.23% | 93.00% | 81.94% |
| 53 | 42 | 187 | 74 | 13 | 19726 | 71.65% | 93.50% | 81.13% |
| 71 | 41 | 181 | 81 | 19 | 19719 | 69.08% | 90.50% | 78.35% |

### AI100 + NN

| Seed | Training yes | TP 找到 | FP 误报 | FN 漏掉 | TN 排除 | Precision | Recall | F1 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 11 | 91 | 188 | 54 | 12 | 19746 | 77.69% | 94.00% | 85.07% |
| 23 | 91 | 189 | 57 | 11 | 19743 | 76.83% | 94.50% | 84.75% |
| 37 | 91 | 189 | 57 | 11 | 19743 | 76.83% | 94.50% | 84.75% |
| 53 | 91 | 190 | 58 | 10 | 19742 | 76.61% | 95.00% | 84.82% |
| 71 | 91 | 189 | 56 | 11 | 19744 | 77.14% | 94.50% | 84.94% |

## 4. Training budget 从100增加到1000

**N/A 的规则：**只有一种 training label 时不能训练，保留为 no model；能训练但没有报出任何电影时，precision=N/A，recall=0。各项 mean 只平均该项有定义的结果，下面明确列分母。没有把 N/A 当作0%或100%。

| Method | Budget | 可训练 /5 | 有定义 precision /5 | Training yes range | Mean precision | Mean recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Random | 100 | 4/5 | 2/5 | 0–2 | 92.86% | 0.87% |
| Random | 200 | 4/5 | 2/5 | 0–4 | 78.26% | 6.62% |
| Random | 500 | 5/5 | 5/5 | 3–7 | 78.88% | 33.10% |
| Random | 1000 | 5/5 | 5/5 | 7–10 | 75.68% | 68.70% |
| NN | 100 | 4/5 | 2/5 | 0–2 | 92.86% | 0.87% |
| NN | 200 | 5/5 | 5/5 | 21–37 | 72.05% | 81.40% |
| NN | 500 | 5/5 | 5/5 | 70–78 | 74.62% | 93.10% |
| NN | 1000 | 5/5 | 5/5 | 85–90 | 75.85% | 92.60% |
| Cluster-bandit | 100 | 4/5 | 2/5 | 0–2 | 92.86% | 0.87% |
| Cluster-bandit | 200 | 4/5 | 4/5 | 0–22 | 62.01% | 85.88% |
| Cluster-bandit | 500 | 5/5 | 5/5 | 94–95 | 66.59% | 95.00% |
| Cluster-bandit | 1000 | 5/5 | 5/5 | 94–95 | 65.49% | 95.80% |
| Query-guided | 100 | 4/5 | 2/5 | 0–2 | 92.86% | 0.87% |
| Query-guided | 200 | 5/5 | 5/5 | 26–28 | 72.52% | 79.70% |
| Query-guided | 500 | 5/5 | 5/5 | 78–81 | 72.81% | 92.10% |
| Query-guided | 1000 | 5/5 | 5/5 | 95–95 | 76.04% | 92.00% |
| AI100 + Random | 100 | 5/5 | 5/5 | 36–36 | 59.72% | 86.00% |
| AI100 + Random | 200 | 5/5 | 5/5 | 36–38 | 70.07% | 87.70% |
| AI100 + Random | 500 | 5/5 | 5/5 | 37–39 | 70.22% | 90.50% |
| AI100 + Random | 1000 | 5/5 | 5/5 | 39–42 | 71.57% | 91.30% |
| AI100 + NN | 100 | 5/5 | 5/5 | 36–36 | 59.72% | 86.00% |
| AI100 + NN | 200 | 5/5 | 5/5 | 60–60 | 79.80% | 88.50% |
| AI100 + NN | 500 | 5/5 | 5/5 | 81–83 | 79.28% | 90.70% |
| AI100 + NN | 1000 | 5/5 | 5/5 | 91–91 | 77.02% | 94.50% |

例如 Random、budget100 的 precision mean=92.86%，实际只来自2个有预测 positives 的 runs；另2个训练出的模型没有报出电影，还有1个不能训练。其可训练 runs 的 mean recall 只有0.88%。因此该高 precision 数字不能理解为一个可靠的方法。Budget1000 的所有30次都可训练，所有 precision 均有定义。

## 5. NN、seed11 的具体错误

此 run 为 TP185、FP56、FN15、TN19744。下面展示 FP 中 score 最高的4条和 FN 中 score 最低的4条，属于预先说明的极端错误示例，不是随机 error sample。Score 是 LR 输出的分数，不是已验证的正确概率。

逐条示例保存在本地。本文保留实验条件、汇总指标和错误分析。

## 6. 完整数据文件

- [全部120次的 counts、quality、status，以及分开的 development cost ledger · per-run-metrics.csv](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-dbpedia-film-10k-p001-v1.zip)
- [Budget1000 的30次结果 · budget1000-per-run.csv](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-dbpedia-film-10k-p001-v1.zip)
- [按 method / budget 汇总，附每个 metric 的有效分母与范围](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/film-selection-summary.csv)
- Budget1000 全部30次的 FP / FN，含原文、row ID、reference 与 score（本地底稿）
- [原始结构化结果 · results.json](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-dbpedia-film-10k-p001-v1.zip)
- 原始 row-level arrays（本地底稿）

CSV 的 precision / recall / F1 / FPR 以0–1保存；本文用百分比显示。Errors CSV 一行是一个 method / seed / row 的错误，同一 record 在不同方法或 seeds 下可能重复出现。不能把这些行数理解为同样多的独立错误 records。

本次展开只读取已有 results 与 scores；未调整训练、threshold、method 或 reference labels，也未进行新的 evaluation-based tuning。
