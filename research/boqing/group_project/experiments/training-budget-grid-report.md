# Dense training-budget grid：19档budget ×5档positives

Budgets：100, 200, 300, 400, 500, 750, 1,000, 1,250, 1,500, 1,750, 2,000, 2,250, 2,500, 2,750, 3,000, 3,500, 4,000, 4,500, 5,000。10k /50k各比较Random、NN、Query-guided，其他设置保持原样。每个N /method对应19×5矩阵；没有新增prevalence levels或data。

新增107,100次policy replay、2,550个budget-specific training attempts，其中2220个LR fits、330个one-class failures。150条canonical trajectories延长到5,000，其1,000 /2,000 prefix与旧run相同。原12,600次results保留，总119,700次replay；新增API calls /spending均0。

加密grid揭示了method与budget的交互：50k /1%的NN最低mean API cost出现在1,250；50k /0.5%的NN仍在1,000，而Query-guided在本轮上界5,000取得最低mean API cost。更多training不保证单调降低cost；5,000处的最低值也不能说明已经定位turnover。具体数字与quality条件见下表。

本轮未扩大所有100个runs均满足reference targets的tested setting /method范围。Heatmaps中的final quality包含audit /fallback，不能将高quality自动解释为standalone proxy成功。Budget是label数量：5,000占10k pool的50%，占50k pool的10%，因此两个N分别展示。

## Continuous quality heatmaps

按用户2026-12-09反馈，主图改为连续的Precision、Recall和F1。先前的0 /100是达标的runs数量，不是quality分数；precision从60%升到85%应在主图中直接显示，不能因为仍低于90%而都画成0。原pass-rate图仅保留为辅助criteria view。该展示修订没有重跑实验或更改90% /90%的cost comparison targets，原frozen plan保持原样。

每格颜色和数字为完整pipeline相对dataset reference的mean metric（百分比），不做threshold clipping。F1先按每个run计算2PR/(P+R)，再对100个runs取mean；不是从mean P /R重新算F1。100个runs是5个models各20个audit draws，不是100个独立queries。

Precision /Recall分别看，F1作综合指标：F1高于90%不代表P和R都高于90%。原criteria只用于另外判断哪些API savings满足指定quality约束，不应替代连续performance分析。低budget可能借助full fallback得到高final quality，因此还须结合cost /census；这些图不是standalone LR的分数。

### 50,000 rows

[Continuous Precision: 50,000 rows · precision-heatmap-50k.png](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-training-budget-grid-v1.zip)

[Continuous Recall: 50,000 rows · recall-heatmap-50k.png](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-training-budget-grid-v1.zip)

[Continuous F1: 50,000 rows · f1-heatmap-50k.png](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-training-budget-grid-v1.zip)

[API savings: 50,000 rows · api-savings-heatmap-50k.png](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-training-budget-grid-v1.zip)

[辅助pass-rate图（不是quality分数） · pass-rate-heatmap-50k.png](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-training-budget-grid-v1.zip)

### 10,000 rows

[Continuous Precision: 10,000 rows · precision-heatmap-10k.png](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-training-budget-grid-v1.zip)

[Continuous Recall: 10,000 rows · recall-heatmap-10k.png](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-training-budget-grid-v1.zip)

[Continuous F1: 10,000 rows · f1-heatmap-10k.png](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-training-budget-grid-v1.zip)

[API savings: 10,000 rows · api-savings-heatmap-10k.png](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-training-budget-grid-v1.zip)

[辅助pass-rate图（不是quality分数） · pass-rate-heatmap-10k.png](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-training-budget-grid-v1.zip)

## Cost-vs-budget curves

[Cost curves · cost-budget-curves.png](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-training-budget-grid-v1.zip)

曲线使用真实budget坐标，连接已测点；heatmaps将不等间隔的19档作为categorical rows。曲线不是未测budget的插值估计，也不是精确break-even boundary。

## 每个setting /method的best tested budget

只在该cell全部100个primary runs均满足reference targets的budgets中，选择最低mean API cost；没有可行budget则写infeasible。该选择使用本轮development results，不能视为unbiased future performance，不自动改global default。所有methods接受相同budget grid，threshold均固定0.030。标为upper edge的5,000只是本轮最大tested budget，尚未定位更大budget是否继续改善或何处发生turnover。

| N | Positives | Method | Best tested budget | Mean API cost | API savings | Mean reference P /R | 比旧1,000 /2,000中的最好结果再省 |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 10,000 | 1.00% | Random | 1,000 | ¥1.261685 | 29.45% | 94.83% /99.00% | ¥0.000000 |
| 10,000 | 1.00% | NN | 1,250 | ¥1.258604 | 29.63% | 94.75% /99.00% | ¥0.046708 |
| 10,000 | 1.00% | Query-guided | 3,000 | ¥1.166060 | 34.80% | 94.29% /99.00% | ¥0.062077 |
| 50,000 | 1.00% | Random | 1,250 | ¥2.479813 | 72.36% | 97.03% /99.48% | ¥0.024344 |
| 50,000 | 1.00% | NN | 1,250 | ¥2.332492 | 74.00% | 97.13% /99.44% | ¥0.060747 |
| 50,000 | 1.00% | Query-guided | 2,750 | ¥2.536468 | 71.73% | 96.81% /99.57% | ¥0.103942 |
| 10,000 | 0.50% | Random | infeasible | — | — | — | — |
| 10,000 | 0.50% | NN | infeasible | — | — | — | — |
| 10,000 | 0.50% | Query-guided | infeasible | — | — | — | — |
| 50,000 | 0.50% | Random | 2,750 | ¥3.857833 | 57.00% | 94.04% /99.17% | ¥0.369815 |
| 50,000 | 0.50% | NN | 1,000 | ¥3.892417 | 56.62% | 94.11% /99.30% | ¥0.000000 |
| 50,000 | 0.50% | Query-guided | 5,000 (upper edge) | ¥3.353094 | 62.63% | 93.81% /99.60% | ¥0.509429 |
| 10,000 | 0.20% | Random | infeasible | — | — | — | — |
| 10,000 | 0.20% | NN | infeasible | — | — | — | — |
| 10,000 | 0.20% | Query-guided | infeasible | — | — | — | — |
| 50,000 | 0.20% | Random | infeasible | — | — | — | — |
| 50,000 | 0.20% | NN | infeasible | — | — | — | — |
| 50,000 | 0.20% | Query-guided | infeasible | — | — | — | — |
| 10,000 | 0.10% | Random | infeasible | — | — | — | — |
| 10,000 | 0.10% | NN | infeasible | — | — | — | — |
| 10,000 | 0.10% | Query-guided | infeasible | — | — | — | — |
| 50,000 | 0.10% | Random | infeasible | — | — | — | — |
| 50,000 | 0.10% | NN | infeasible | — | — | — | — |
| 50,000 | 0.10% | Query-guided | infeasible | — | — | — | — |
| 10,000 | 0.05% | Random | infeasible | — | — | — | — |
| 10,000 | 0.05% | NN | infeasible | — | — | — | — |
| 10,000 | 0.05% | Query-guided | infeasible | — | — | — | — |
| 50,000 | 0.05% | Random | infeasible | — | — | — | — |
| 50,000 | 0.05% | NN | infeasible | — | — | — | — |
| 50,000 | 0.05% | Query-guided | infeasible | — | — | — | — |

## One-class与cost accounting

下表按150个model configurations /budget计数，未训练成功的case仍进入final pipeline、fallback和cost统计。找到更多training positives只是mechanism diagnostic，不直接等于payoff。

| Budget | One-class models /150 | All-runs reference-feasible gate cells /30 |
| ---: | ---: | ---: |
| 100 | 123 | 9 |
| 200 | 61 | 9 |
| 300 | 44 | 9 |
| 400 | 36 | 9 |
| 500 | 32 | 9 |
| 750 | 17 | 9 |
| 1,000 | 14 | 9 |
| 1,250 | 8 | 9 |
| 1,500 | 3 | 9 |
| 1,750 | 2 | 9 |
| 2,000 | 2 | 9 |
| 2,250 | 2 | 9 |
| 2,500 | 1 | 9 |
| 2,750 | 1 | 9 |
| 3,000 | 0 | 9 |
| 3,500 | 0 | 9 |
| 4,000 | 0 | 9 |
| 4,500 | 0 | 9 |
| 5,000 | 0 | 9 |

Training、routing、audit、remaining fallback按互斥row masks计费，paid labels只付一次。所有cache responses的usage仍按每policy各自访问的rows计入logical API cost，不能把cache当免费，也不能把119,700个replay costs加成实际账单。本轮无新provider requests。API-only口径下census的费用等于Full scan；额外local cost仍可能让完整monetary cost更高。

## Verification与边界

- 原inputs、embeddings、50,475条real responses和1,000 /2,000 results的frozen hashes未改变。150条canonical trajectories的未查询label扰动检查通过；全部2,550个新budget models使用对应prefix，旧300个prefix matches也通过。
- 107,100个新runs的stage masks、audit bounds /stopping、outputs、reference /oracle metrics和API costs独立重建。Budget100的三种samplers在同seed /execution下output与API cost一致，共4,200个cross-method comparisons通过。
- Reference labels只参与evaluation，sampler只有按batch揭示的oracle labels。每个budget仅用对应prefix训练；较大budget发现的labels不用于较小budget模型。
- Sampler timings是同一5,000-step trajectory的cumulative prefix estimates，不是读取cached prefixes的几毫秒。Pure audit interval memoization保持算法和数值不变，但影响CPU timing；不与旧timings作speedup比较。完整cold embedding和hardware monetary bill未新测。
- Raw LR score0.030保持固定，没有per-budget threshold optimization或probability calibration。Full scan自身的reference precision在extremely rare settings也可能失败，oracle-relative audit无法保证纠正oracle-reference disagreement。
- 所有budgets、sizes和prevalences存在大量data /model-prefix overlap。这是dependent development sweep，不是新的independent confirmation；best-on-grid选择需要fresh data验证后才能推广。
- Direct score0.5 controls、original-five audits、全部failures、pre-audit quality与stage breakdown都保留在CSV中。热力图只展示primary gate；当前global default未自动改变。

## 文件

- [Frozen plan](../training-budget-grid-plan.md)
- [Verification · verification.json](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-training-budget-grid-v1.zip)
- [All2280 summary groups · grid-summary.csv](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-training-budget-grid-v1.zip)
- [Primary gate570 cells · primary-gate-summary.csv](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-training-budget-grid-v1.zip)
- [All119700 policy runs · grid-runs.csv](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-training-budget-grid-v1.zip)
- [Best tested budgets](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/best-tested-budgets.csv)
- [50k Precision PDF · precision-heatmap-50k.pdf](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-training-budget-grid-v1.zip)
- [50k Recall PDF · recall-heatmap-50k.pdf](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-training-budget-grid-v1.zip)
- [50k F1 PDF · f1-heatmap-50k.pdf](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-training-budget-grid-v1.zip)
- [50k savings PDF · api-savings-heatmap-50k.pdf](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-training-budget-grid-v1.zip)
- [10k Precision PDF · precision-heatmap-10k.pdf](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-training-budget-grid-v1.zip)
- [10k Recall PDF · recall-heatmap-10k.pdf](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-training-budget-grid-v1.zip)
- [10k F1 PDF · f1-heatmap-10k.pdf](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-training-budget-grid-v1.zip)
- [10k savings PDF · api-savings-heatmap-10k.pdf](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-training-budget-grid-v1.zip)
