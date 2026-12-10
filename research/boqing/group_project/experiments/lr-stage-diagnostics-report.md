# LR 本身、routing、audit /fallback与cost：回顾性诊断

日期：2026-12-09。没有新 data 或 API calls；旧 experiments、criteria、routing threshold与cost ledger保持不变。

**结论：final quality确实会掩盖LR差异，但不能全部归因于audit /fallback。下方50k /1% /NN例子的主要corrections发生在routing；极rare setting则经常在audit /fallback阶段查询到几乎全部rows。更多training也没有使standalone LR quality单调上升。**

## 三种evaluation，分别回答什么

| View | Population | 能回答的问题 |
| --- | --- | --- |
| Standalone LR | 所有models使用同一20,000条、200 positives（1%）的evaluation set | training budget /selection改变后，LR本身学得怎么样？ |
| Stage comparison | 对每个model，固定其未用于training的query rows，依次比较LR、routing后、audit /fallback后 | 哪个阶段修正或引入了errors？ |
| Final quality与cost | 原完整query pool | 实际pipeline最终输出怎么样，共用了多少钱？ |

固定20k set与所有training/query pools按row ID、normalized text和title无重叠，但它之前已用于curation与method分析。本次是retrospective development diagnosis，不能称为新的independent confirmation。所有heldout quality均按evaluation prevalence=1%报告；heatmap columns是query/training pool的prevalence，不能把它们误称为对应rare prevalence下的deployment Precision。

LR独立判yes/no使用原decision threshold0.5；实际pipeline的0.03是routing gate，用来决定哪些rows交给DeepSeek。没有重新调这两个threshold。LR score也没有在此被宣称为calibrated probability。

One-class表示无法fit LR，standalone metrics记N/A。已经fit但不预测任何yes时，Precision也记N/A，Recall/F1仍按实际confusion matrix计算；均值旁保存每个metric的有效分母。Pipeline cost保留所有失败cases。Top learning curves的mean只包含defined metrics，不把不能训练的case伪装成0分或DeepSeek分数。

## 当前50k /1% /NN：quality相近，cost先降后升

| Budget | LR Precision /Recall（固定20k） | LR F1 | Final query Precision /Recall | API cost | API savings |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 500 | 75.90% /93.20% | 83.59% | 96.79% /99.60% | ¥2.7309 | 69.56% |
| 1,000 | 77.50% /96.00% | 85.76% | 97.13% /99.42% | ¥2.4182 | 73.05% |
| 1,250 | 78.57% /96.00% | 86.41% | 97.13% /99.44% | ¥2.3325 | 74.00% |
| 2,000 | 75.75% /96.80% | 84.99% | 97.28% /99.57% | ¥2.3932 | 73.33% |
| 5,000 | 73.63% /98.00% | 84.08% | 97.10% /99.60% | ¥2.6448 | 70.52% |

上表各budget均5/5 models可训练。LR更少漏掉films的同时可能增加false positives，所以Precision与F1不一定随budget提高；final query Precision接近97%，也不能据此认为所有LR一样好。固定evaluation与query是不同population，不能将表中两列Precision直接相减作为correction数量。

[NN单独对照：LR learning /final quality /cost · nn-learning-final-cost-p1pct-50k.png](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-lr-stage-diagnostics-v1.zip)

中排stage图只在同一个model内部固定untrained rows。NN /Query-guided会优先把positives选入training，所以随着budget增大，剩余subset的positive prevalence也会改变；不能把中排跨budget的F1下降直接解释成LR退步。判断learning用上排固定20k；判断stage corrections用同一budget内的三条线及逐条error accounting。

[Learning, corrections and cost: 50k /1% · quality-cost-p1pct-50k.png](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-lr-stage-diagnostics-v1.zip)

### Cost分解（同一50k /1% /NN）

| Budget | Training | Routing | Audit | Remaining fallback | Total API cost |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 500 | ¥0.0882 | ¥1.0826 | ¥1.5601 | ¥0.0000 | ¥2.7309 |
| 1,000 | ¥0.1764 | ¥0.6027 | ¥1.6390 | ¥0.0000 | ¥2.4182 |
| 1,250 | ¥0.2198 | ¥0.4525 | ¥1.6602 | ¥0.0000 | ¥2.3325 |
| 2,000 | ¥0.3522 | ¥0.3336 | ¥1.7074 | ¥0.0000 | ¥2.3932 |
| 5,000 | ¥0.8765 | ¥0.1562 | ¥1.6121 | ¥0.0000 | ¥2.6448 |

以budget1,250为例，routing平均修正91.00个LR errors、引入5.20个reference errors；随后audit /fallback平均修正0.20个、引入0.70个。这些是同一未训练query rows上的逐条比较。此setting没有census，remaining fallback cost为0；主要quality变化已在routing发生。

Audit仍占较大cost，却未必修正许多errors：它还要通过抽查确认auto-no区域没有漏掉太多matches。Quality变化小不代表audit查询少；相反，certification本身就可能很贵。DeepSeek也会与reference有分歧，因此oracle correction并非只会改善reference quality。

Budget增大，training cost上升、routing cost下降，audit cost不一定同步下降。总cost的低点由这些项共同决定；standalone F1高、找到更多positives，都不能单独保证payoff。

## 0.1% positives：LR改善被接近Full scan的过程掩盖

| 50k /NN budget | LR Precision /Recall（固定1% evaluation） | LR F1 | Final query Precision | Census runs /100 | API savings |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1,000（4/5 fits） | 91.94% /39.62% | 51.15% | 73.53% | 100 | 0.00% |
| 2,000（5/5 fits） | 89.38% /65.50% | 75.42% | 73.58% | 98 | 0.38% |
| 5,000（5/5 fits） | 81.38% /86.30% | 83.74% | 73.60% | 98 | 0.36% |

Budget2,000与5,000均5/5 fits，LR Recall /F1有所改善，但final Precision仍接近Full DeepSeek的73.53%，API savings也接近0。Budget1,000只有4/5 fits，mean质量带有survivor conditioning，不能忽略这个分母直接比较。

Census表示所有rows最终都被DeepSeek处理，不等同于代码中的fallback flag：audit本身也可能走到100%查询，所以看“fallback=0”不能断言没有Full scan。

[Learning, corrections and cost: 50k /0.1% · quality-cost-p0p1pct-50k.png](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-lr-stage-diagnostics-v1.zip)

### 同一个rare setting，不同discovery已经产生明显差异

固定50k query /0.1% positives /budget2,000，三种methods均5/5 fits。Standalone F1仍统一在同一20k /1% evaluation计算。

| Method | Standalone LR F1 | Final query Precision | API cost | Nominal API savings | Census runs /100 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Random | 13.99% | 73.53% | ¥8.9571 | 0.18% | 99 |
| NN | 75.42% | 73.58% | ¥8.9397 | 0.38% | 98 |
| Query-guided | 81.80% | 74.10% | ¥7.3511 | 18.08% | 0 |

Discovery的learning效果并没有消失：Random、NN、Query-guided的LR F1差异很大，却在final Precision中被压缩。Query-guided还能节省约18.08%的API cost，不能把整个0.1% setting简单概括成“全部Full scan /零savings”。

这18.08%是nominal savings。Final Precision约74.10%，未满足原90%要求；Full DeepSeek在此query上本身也只有73.53% Precision。应同时报告相对baseline的cost–quality operating point，以及是否满足原absolute targets，而不是因为target未通过就删除这个有价值的结果。没有改target或根据本次20k结果换default。

## Standalone LR heatmaps

每一格都使用相同20k evaluation /1% positives。Columns描述training pool的positives比例；数字是continuous quality，不是pass rate。

[50,000 training/query rows：LR Precision heatmap · standalone-lr-precision-50k.png](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-lr-stage-diagnostics-v1.zip)
[50,000 training/query rows：LR Recall heatmap · standalone-lr-recall-50k.png](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-lr-stage-diagnostics-v1.zip)
[50,000 training/query rows：LR F1 heatmap · standalone-lr-f1-50k.png](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-lr-stage-diagnostics-v1.zip)

[10,000 training/query rows：LR Precision heatmap · standalone-lr-precision-10k.png](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-lr-stage-diagnostics-v1.zip)
[10,000 training/query rows：LR Recall heatmap · standalone-lr-recall-10k.png](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-lr-stage-diagnostics-v1.zip)
[10,000 training/query rows：LR F1 heatmap · standalone-lr-f1-10k.png](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-lr-stage-diagnostics-v1.zip)

## 之前的实验：哪些是LR，哪些是pipeline

| 实验 | 此次复查 | 正确解释 |
| --- | --- | --- |
| 最初Random LR pilot（C=1，15 runs） | 按原training IDs重建，补固定20k LR metrics；原pre-audit metrics逐项复现 | 全部census后的高quality来自Full DeepSeek，不是LR达到同等水平 |
| 早期C /Random /NN diagnostics（160 records） | 补相同evaluation的LR metrics；保留原C、budgets与one-class | 原pre-query output包含paid training answers；已有unqueried metrics与本次固定evaluation的population不同 |
| Curation /selection comparison（120 records） | 重现已保存20k test predictions与metrics | 这批20k numbers本来就是standalone LR，并没有被audit盖住；同报告的cost来自另一个10k query pool |
| Score routing（315 policies）与threshold sweep（24 levels） | 加入对应固定LR的20k metrics，保留各threshold原cost | 同一个LR changing gate会改变routing /audit cost；不是LR越调越聪明 |
| Fresh query（10 models、200 primary gate runs） | 重现原pool scores，补固定20k LR与paired stages | Final quality属于pipeline；本次20k复查不产生新的fresh confirmation |
| Scale /rare-positive grid /1,000 vs2,000 /dense budgets | 当前19档grid包含这些settings与旧budgets；复查57,000 primary gate runs | 所有final图需要与LR-only、oracle coverage及cost一起解释 |

### 原curation study：training budget1,000

| Selection | LR Precision /Recall（20k） | Final query Precision /Recall（原10k） | 原API savings |
| --- | ---: | ---: | ---: |
| Random | 75.68% /68.70% | 97.03% /98.00% | 0.00% |
| NN | 75.85% /92.60% | 96.06% /97.40% | 18.06% |
| Cluster-bandit | 65.49% /95.80% | 97.03% /98.00% | 0.00% |
| Query-guided | 76.04% /92.00% | 96.27% /98.00% | 18.08% |
| Curator + Random | 71.57% /91.30% | 97.03% /98.00% | 0.00% |
| Curator + NN | 77.02% /94.50% | 96.65% /97.60% | 18.06% |

Curator表示simulated human curation（Codex代替用户挑examples），不是DeepSeek selector；curator工作和local compute尚未计价。这里使用原audit重复次数，不能与后续100次audit均值当成完全相同protocol。

### 原threshold sweep：LR本身没有变化

| Gate | 固定LR Precision /Recall（20k） | Final query Precision /Recall（10k） | Mean API cost | API savings |
| ---: | ---: | ---: | ---: | ---: |
| 0.000 | 75.85% /92.60% | 97.03% /98.00% | ¥1.7981 | 0.00% |
| 0.010 | 75.85% /92.60% | 97.03% /98.00% | ¥1.0994 | 38.86% |
| 0.030 | 75.85% /92.60% | 97.03% /98.00% | ¥1.0211 | 43.21% |
| 0.050 | 75.85% /92.60% | 97.52% /98.00% | ¥1.2377 | 31.17% |
| 0.100 | 75.85% /92.60% | 97.71% /98.00% | ¥1.3424 | 25.34% |
| 0.500 | 75.85% /92.60% | 97.43% /97.45% | ¥1.5731 | 12.51% |
| 1.000 | 75.85% /92.60% | 97.03% /98.00% | ¥1.7981 | 0.00% |

## Verification与使用边界

- Dense grid共2,850个model attempts，其中2,504个可训练models用原IDs /labels /settings重建，所有已存pool scores、0.5 decisions与0.03 routing decisions均复现；346个one-class cases保留N/A。另复查fresh10个models。
- 57,200次primary gate runs的final metrics由stored outputs重建，与旧records逐项一致；同一untrained rows上，raw errors减去每阶段修正数、加上新引入数，等于final errors。Stage costs之和等于原total。
- P/R/F1的quality均值按5个models组织；20次audit只是同一个model下的重复，不是20个新的LR models或独立queries。Raw model evidence保存coefficients、training IDs和packed heldout predictions，支持复核。
- 本次是diagnostic refits与plotting，不是新的paid scan，也没有重跑sampling/audit或修改旧results。所有source hashes保留；没有重新挑有利seeds或移除失败cases。
- 早期C diagnostics的one-class records原本没有audit ledger；这部分按原protocol的full fallback规则记完整oracle cost，并用historical_cost_origin标注。可训练cases使用原存ledger，没有补造observed audit结果。
- API cost来自原query的真实token usage valuation，research refit与20k evaluation成本不混入deployment ledger；原local compute/hardware仍未完整计价。

现在可以清楚分开：LR是否学得更好；哪些errors由oracle修正；这些training、routing、certification开销加起来，是否比Full scan便宜。最终的research结论需要同时依赖这三层证据。

## Artifacts

- [全部model diagnostics · model-diagnostics.csv](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-lr-stage-diagnostics-v1.zip)、[全部primary stage records · policy-stage-diagnostics.csv](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-lr-stage-diagnostics-v1.zip)、[summary与有效分母](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/lr-stage-summary.csv)。
- [历史295条model records · historical-models.csv](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-lr-stage-diagnostics-v1.zip)、[历史summary · historical-summary.csv](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-lr-stage-diagnostics-v1.zip)、[原315条routing policies对照 · historical-routing-policies.csv](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-lr-stage-diagnostics-v1.zip)、[threshold对照 · historical-threshold-comparison.csv](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-lr-stage-diagnostics-v1.zip)。
- [Diagnostic plan · plan.json](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-lr-stage-diagnostics-v1.zip)、原source hashes（本地底稿）、[verification · verification.json](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-lr-stage-diagnostics-v1.zip)。
- `lr_stage_diagnostics.py`产生诊断records，`report_lr_stage_diagnostics.py`产生本报告与图；均只使用local artifacts。
