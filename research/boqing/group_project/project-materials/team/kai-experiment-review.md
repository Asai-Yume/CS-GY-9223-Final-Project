# Kai 的实验核对

核对版本为 2026-12-10 读取的私有仓库 main，commit `a147b17`。Jev baseline、四个 filters 的 DeepSeek full scan 和 Jev → DeepSeek 的比较均已有结果。十个 Jev filters 的 Precision、Recall、FPR 和 F1 可由报告中的 TP、FP、预测为 yes 的数量及人工标注的 positives 数复算，全部与报告的舍入值一致。[仓库快照](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/tree/a147b17b1f1b65b72583e7ac643cd60d55d05768) · [Jev 原始汇总表](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/blob/a147b17b1f1b65b72583e7ac643cd60d55d05768/reports/J2.md#L47-L63)

## 实验覆盖

| 阶段 | 实际工作 | 可用于论文的内容 |
| --- | --- | --- |
| J1–J2 | 在 DBpedia、Jigsaw 和 Toxic Conversations 的 10 个 filters 上逐行跑 Jev。主表有 1,428,713 个 row/filter 判断。固定 threshold 为 0.5，另报告了 0.3 和 0.7 | Jev 单独使用时的质量、成本，以及 positives 变少时 Precision 如何变化 |
| J3–J4c | 用 human labels 模拟按次标注，在相同的表上比较 random-sample proxy、discovery 和 audit | 当前 J4 已修正 false reject、Toxic 自然表的 Chung 对照、discovery Recall 和 H1 AUC。引用仓库里的修正版 |
| J5 | 做 DeepSeek pilot，并在 DBpedia 上改变表大小和 positives 比例，得到 70 个可行设置。表规模实验用 human labels 作 oracle | 特别难通过 audit 的条件，以及哪些设置在给定预算内可以通过 |
| J6 | 复用 9,000 个 pilot labels，新增 500,571 个 DeepSeek 判断。这四个 filters 分别是 film、organism、threat 和 toxic。随后在 17 个设置上做 replay，并对 2,250 条 Toxic 评论做配对 prompt A/B | 同一批数据上的 Jev、DeepSeek 和两者组合，以及对 DeepSeek 的一致程度和对人工答案的质量之间的差别 |

147,750 出现在两个不同的 DeepSeek full-pass 项目中。film 和 organism 各有 150,000 行，各复用 2,250 个 pilot labels，各新增 147,750 个判断。这些请求属于 Kai 的记录，Boqing 本机的支出按自己的 API 回执归集。[J4c](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/blob/a147b17b1f1b65b72583e7ac643cd60d55d05768/reports/J4.md#L1-L10) · [J5 表规模实验](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/blob/a147b17b1f1b65b72583e7ac643cd60d55d05768/reports/J5.md#L117-L139) · [J6 full pass](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/blob/a147b17b1f1b65b72583e7ac643cd60d55d05768/reports/J6.md#L28-L53)

## 可直接引用的同表对照

下表使用 Kai 自己的完整数据池和各自自然的 positive 比例，质量均对照 dataset reference labels。Jev 固定 threshold 为 0.5。

| Filter | Rows | Jev Precision | Jev Recall | DeepSeek Precision | DeepSeek Recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| DBpedia film | 150,000 | 98.7% | 99.0% | 82.6% | 99.5% |
| DBpedia organism | 150,000 | 46.5% | 97.3% | 60.6% | 97.8% |
| Jigsaw threat | 159,571 | 21.3% | 95.0% | 12.3% | 96.7% |
| Toxic Conversations | 50,000 | 20.0% | 80.4% | 18.0% | 84.3% |

在 100,000 行中固定只有 100 个 positives 时，Jev 对 film、threat、organism 的平均 Recall 分别为 98.4%、94.8%、97.6%，Precision 为 49.8%、8.1%、0.5%。同样的 positives 比例，filter 本身就能让 Precision 相差近百倍。[Jev 自然表与 rare-positive 表](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/blob/a147b17b1f1b65b72583e7ac643cd60d55d05768/reports/J2.md#L47-L128) · [DeepSeek 自然表](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/blob/a147b17b1f1b65b72583e7ac643cd60d55d05768/reports/J6.md#L42-L53)

## Toxic 上少调 DeepSeek 的 payoff

Jev → DeepSeek 先用 Jev 看全部记录，再让 DeepSeek 复核 Jev 报 yes 的记录。下表在 Kai 的同一批 50,000 条评论上比较单次查询。两列金额均为估算的 API cost，沿用 Kai 报告里的两套美元单价，Jev 统一按每百万 input tokens $0.042。DeepSeek 用该 filter 的平均 tokens 估价。

| 方法 | Jev 次数 | DeepSeek 次数 | Precision | Recall | Off-peak API cost | Peak API cost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full DeepSeek | 0 | 50,000 | 18.0% | 84.3% | $0.9037 | $1.8073 |
| Full Jev | 50,000 | 0 | 20.0% | 80.4% | $0.7115 | $0.7115 |
| Jev → DeepSeek | 50,000 | 15,950 | 22.2% | 76.2% | $0.9998 | $1.2880 |

与 Full DeepSeek 相比，这个组合少了 68.1% 的 DeepSeek calls，Precision 增加 4.2 个百分点，Recall 下降 8.1 个百分点。按 Kai 的 off-peak 单价，合计贵约 10.6%，按 peak 单价则便宜约 28.7%。如果目标是维持 Full scan 的 Recall、最多差 1 个百分点，两种价格下都无法满足这个质量要求。S5b 在代码中固定记为 accepted，它没有对 Jev 排除的行做独立 audit。[Jev token 成本](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/blob/a147b17b1f1b65b72583e7ac643cd60d55d05768/reports/J2.md#L29-L45) · [J6 质量和费用表](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/blob/a147b17b1f1b65b72583e7ac643cd60d55d05768/reports/J6.md#L66-L129) · [组合方法的代码](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/blob/a147b17b1f1b65b72583e7ac643cd60d55d05768/src/needle/j6.py#L202-L206)

Toxic 的配对 prompt A/B 另有 2,250 条评论。Prompt B 的 Recall 从 86.4% 变为 84.8%，FPR 从 32.6% 变为 34.2%。这批数据没有观察到改善。这个 pilot 特意选了 250 个 positives 和 2,000 个 negatives，论文应使用它作为配对的 prompt 比较，自然表质量取上面的 50,000 行结果。[J6 prompt A/B](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/blob/a147b17b1f1b65b72583e7ac643cd60d55d05768/reports/J6.md#L55-L64)

## 一项需要核对的 S3 结果

J6 对每个 seed 都用 200 和 1,000 个 training labels 分别调用同一函数。若 200 条恰好全属一类，函数会为七个 audit budgets 各写一行 S3，并把 training budget 写成 1,000。真正的 1,000-label 调用又会为相同的键各写一行。这样可能把额外的 Full scan 记录算进 S3 的通过率和平均费用。[写入分支](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/blob/a147b17b1f1b65b72583e7ac643cd60d55d05768/src/needle/j6.py#L134-L147) · [外层两次调用](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/blob/a147b17b1f1b65b72583e7ac643cd60d55d05768/src/needle/j6.py#L254-L258)

本地用 1,800 条合成记录执行了原函数。固定同一个 seed，让前 200 条全为 negatives、前 1,000 条含 40 个 positives。两次调用各写出 7 行标为 1,000 的 S3 记录，共有 7 个重复键。另运行了仓库里涵盖 Jev、J6 计分、audit、抽表等的 31 个离线测试，全部通过。实际数据上受影响的设置和幅度仍须查 `j6_runs.parquet`。校正时只让实际 budget 为 1,000 的调用写 S3，再用现有 cache 重算。Jev 和 Jev → DeepSeek 使用独立的代码路径。

## 合并到团队 paper

Kai 的自然表可直接在自己的实验设置内与 Full DeepSeek 配对。要和 Boqing 的 NN proxy 比较，应先对齐记录、predicate、reference labels 和评估集合。例如 Kai 的 Toxic 是 50,000 条，Boqing 的是 49,880 条。两边的 embeddings 也不同。Kai 的成本表保存总 input 和 output tokens，已提交的采集代码没有持久化 DeepSeek 每条请求的 cache-hit / cache-miss 数。若要还原 Boqing 主表的统一人民币计价，需要这些 usage 明细，或明确给出 cache-hit 比例的假设和费用范围。[Kai 的采集代码](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/blob/a147b17b1f1b65b72583e7ac643cd60d55d05768/src/needle/fill_llm.py#L282-L286) · [Boqing 的实验表](../../experiments/workplan-results.md)

GitHub 有代码、Markdown 报告和 artifact 校验值。核读报告与代码后，本次在已连接的 Google Drive 和本机搜索中未找到对应的数据包。核对 S3 用 `results.zip` 里的 `j6_runs.parquet`；把两人的 Jev 和 DeepSeek 预测放在同一批记录上，还需 `labels.zip` 和 `processed-data.zip`。重跑 Kai 的 proxy 才需要 `embeddings.zip`。这些核对可以使用已有预测。[共享文件清单](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/blob/a147b17b1f1b65b72583e7ac643cd60d55d05768/ARTIFACTS.md)

## 收到原始结果包后的核对

Kai 提供的 J6 run table 共保留 11,942 条 S3 记录，其中 42 条为重复键，共有 11,900 个不同设置与运行组合。重复出现在 3 个实验条件。S5、S5b 及其他方法未发现重复键。[结果包与核对明细](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/kai-research-results.zip)
