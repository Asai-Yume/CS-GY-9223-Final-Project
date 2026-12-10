# Scale confirmation：固定threshold0.030，10k与50k对比

日期：2026-12-08。已完成真实50k DeepSeek non-thinking scan，两个预设sizes的20个LR fits、840次policy replay与逐条provenance检查。

**50k主candidate：NN gate0.030，mean API cost ¥2.418188，Full scan ¥8.972260，API savings 73.05%；reference quality targets通过100/100次。**

## 本轮回答的问题

Training budget固定1000、reference prevalence固定1%、routing threshold固定0.030、embeddings /LR /audit不变，增加pool size后，完整policy需要支付的oracle labels和API cost如何变化？

原official-test split中剩余untouched rows不足以构建50k /1% pool。因此本轮从unused train rows构造50k /500 reference films，再在看到任何新oracle answers之前分层抽取其中10k /100 films作为matched control。两个sizes具有相同source split和预设negative-class mixture。

新50k与此前使用的40,100条records无row ID、normalized full text或normalized title重复；50k内部也按这三种规则去重。10k属于50k，二者不是independent replications。它们使用相同seed编号，但不同N的random permutations并不代表完全相同training rows。

每个size分别重新获取training labels、训练5个Random LR和5个NN LR。两种sampler均有direct score0.5与routing gate0.030两种execution，接入相同audit；primary每种policy为5个models ×20 audit draws。所有失败、one-class和census runs都保留。没有在新pool上重新选择threshold、C、training budget或sampler。

## 主要结果

| N | Policy | Mean API cost | API savings | Mean precision | Mean recall | Reference target passes | Audit passes | Census |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10,000 | Full DeepSeek scan | ¥1.788464 | 0% | 94.29% | 99.00% | 1/1 | — | 1/1 |
| 10,000 | Random LR direct + audit | ¥1.788464 | 0.00% | 94.29% | 99.00% | 100/100 | 0/100 | 100/100 |
| 10,000 | Random LR gate0.030 + audit | ¥1.261685 | 29.45% | 94.83% | 99.00% | 100/100 | 100/100 | 0/100 |
| 10,000 | NN LR direct + audit | ¥1.759500 | 1.62% | 94.09% | 98.93% | 100/100 | 80/100 | 91/100 |
| 10,000 | NN LR gate0.030 + audit | ¥1.318709 | 26.27% | 94.62% | 99.00% | 100/100 | 100/100 | 0/100 |
| 50,000 | Full DeepSeek scan | ¥8.972260 | 0% | 96.51% | 99.60% | 1/1 | — | 1/1 |
| 50,000 | Random LR direct + audit | ¥8.972260 | 0.00% | 96.51% | 99.60% | 100/100 | 0/100 | 100/100 |
| 50,000 | Random LR gate0.030 + audit | ¥2.512183 | 72.00% | 97.17% | 99.50% | 100/100 | 100/100 | 0/100 |
| 50,000 | NN LR direct + audit | ¥8.972260 | 0.00% | 96.51% | 99.60% | 100/100 | 0/100 | 100/100 |
| 50,000 | NN LR gate0.030 + audit | ¥2.418188 | 73.05% | 97.13% | 99.42% | 100/100 | 100/100 | 0/100 |

这些precision /recall属于完整pipeline，包含training answers、routing、audit corrections和可能的fallback，不是standalone LR accuracy。Audit以DeepSeek为oracle；dataset reference labels独立评估最终quality。Census表示所有rows都被oracle处理，API层面没有savings。100次replay只有5个models，不是100个independent queries。

**本轮最重要的三个observations：**

- 50k上Random与NN的direct-proxy policies均达到census；接入固定gate0.030后，两者都有明显API savings。因此本轮payoff不仅依赖discovery，还依赖execution policy。
- 50k上NN training平均找到212个oracle positives，Random为10.2个；但NN比Random的API savings只高约1.05 percentage points，约¥0.094/query。Positive yield不是cost payoff的替代指标。
- 10k control上NN savings为26.27%，Random为29.45%；NN没有赢过Random。此前独立fresh10k pool的NN savings43.22%也未在这个control重复到同一数值。固定policy在新pool仍有savings，但幅度与方法ranking依赖pool。

[Scale comparison · scale-query-comparison.png](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-dbpedia-scale-10k-50k-p001-v1.zip)

## NN gate0.030：cost来自哪里

| N | Training rows / cost | Routing rows / cost | Audit rows / cost | Fallback rows / cost | Total oracle rows | API margin |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10,000 | 1000.0 / ¥0.1756 | 577.8 / ¥0.1018 | 5804.2 / ¥1.0413 | 0.0 / ¥0.0000 | 7382.0 | ¥0.469755 |
| 50,000 | 1000.0 / ¥0.1764 | 3451.2 / ¥0.6027 | 9110.2 / ¥1.6390 | 0.0 / ¥0.0000 | 13561.4 | ¥6.554072 |

N=10,000：audit在5% /20% /50% /80% /100% checkpoints停止次数为0 /0 /37 /63 /0；precision range 94.29%–95.19%，recall range 99.00%–99.00%。

N=50,000：audit在5% /20% /50% /80% /100% checkpoints停止次数为0 /100 /0 /0 /0；precision range 96.69%–97.45%，recall range 99.40%–99.60%。


Audit是在unknown strata上抽样，因此“20% checkpoint”不是总N的20%。API margin是Full scan减去policy API cost，尚需覆盖local overhead。较大N的变化同时包含固定training1000占比下降、NN可找到的positive数量变化以及audit统计证据变化；不能仅凭这两个points将全部变化归因于其中一个机制。

## 每个model的discovery结果

| N | Sampler | Seed | Training positives /1000 | Mean oracle rows | Mean API cost | Reference passes /20 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 10,000 | random | 11 | 9 | 8219.8 | ¥1.469257 | 20/20 |
| 10,000 | random | 23 | 9 | 6935.0 | ¥1.239392 | 20/20 |
| 10,000 | random | 37 | 11 | 6751.8 | ¥1.205927 | 20/20 |
| 10,000 | random | 53 | 7 | 5922.0 | ¥1.057139 | 20/20 |
| 10,000 | random | 71 | 9 | 7480.7 | ¥1.336708 | 20/20 |
| 10,000 | nearest_neighbor | 11 | 91 | 7323.4 | ¥1.307788 | 20/20 |
| 10,000 | nearest_neighbor | 23 | 89 | 6811.8 | ¥1.216109 | 20/20 |
| 10,000 | nearest_neighbor | 37 | 89 | 7426.8 | ¥1.327276 | 20/20 |
| 10,000 | nearest_neighbor | 53 | 89 | 7680.2 | ¥1.372099 | 20/20 |
| 10,000 | nearest_neighbor | 71 | 89 | 7667.8 | ¥1.370272 | 20/20 |
| 50,000 | random | 11 | 11 | 14406.0 | ¥2.572369 | 20/20 |
| 50,000 | random | 23 | 12 | 14395.0 | ¥2.563332 | 20/20 |
| 50,000 | random | 37 | 8 | 13712.0 | ¥2.443199 | 20/20 |
| 50,000 | random | 53 | 13 | 14751.5 | ¥2.635777 | 20/20 |
| 50,000 | random | 71 | 7 | 13140.0 | ¥2.346238 | 20/20 |
| 50,000 | nearest_neighbor | 11 | 220 | 13638.0 | ¥2.436812 | 20/20 |
| 50,000 | nearest_neighbor | 23 | 210 | 13361.0 | ¥2.382226 | 20/20 |
| 50,000 | nearest_neighbor | 37 | 197 | 13692.0 | ¥2.436480 | 20/20 |
| 50,000 | nearest_neighbor | 53 | 219 | 13524.0 | ¥2.410975 | 20/20 |
| 50,000 | nearest_neighbor | 71 | 214 | 13592.0 | ¥2.424445 | 20/20 |

## Local compute与conditional payoff

API-only savings不等于已经测得end-to-end monetary savings。以下只计量embedding load+compute、sampler、LR fit+predict、routing construction、audit本机active时间；warm假设已存在embeddings，cold另计本轮独立测得的embeddings。API waiting /reserved-machine time、storage、process startup、baseline client CPU及其他未测overhead未包含。

| N | NN warm active time | NN cold active time | API margin | Cold break-even rate | Warm break-even rate |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 10,000 | 0.1029s | 10.2793s | ¥0.469755 | ¥164.52/hour | ¥16436.31/hour |
| 50,000 | 0.9209s | 44.3019s | ¥6.554072 | ¥532.59/hour | ¥25620.88/hour |

Break-even rate按API margin ÷ measured active time换算。它是假设所有已测phase按同一active-compute rate计价、且未测overhead为零时的conditional上限，不是cloud vendor quote或实际账单。未测overhead会进一步消耗margin。它也不是按N估计出的精确break-even point。

| N | Hypothetical active rate | NN cold API + measured compute | NN warm API + measured compute | Full-scan API reference |
| ---: | ---: | ---: | ---: | ---: |
| 10,000 | ¥1/hour | ¥1.321564 | ¥1.318737 | ¥1.788464 |
| 10,000 | ¥5/hour | ¥1.332986 | ¥1.318852 | ¥1.788464 |
| 10,000 | ¥10/hour | ¥1.347262 | ¥1.318995 | ¥1.788464 |
| 10,000 | ¥25/hour | ¥1.390093 | ¥1.319423 | ¥1.788464 |
| 10,000 | ¥50/hour | ¥1.461477 | ¥1.320138 | ¥1.788464 |
| 50,000 | ¥1/hour | ¥2.430494 | ¥2.418444 | ¥8.972260 |
| 50,000 | ¥5/hour | ¥2.479718 | ¥2.419467 | ¥8.972260 |
| 50,000 | ¥10/hour | ¥2.541248 | ¥2.420746 | ¥8.972260 |
| 50,000 | ¥25/hour | ¥2.725840 | ¥2.424583 | ¥8.972260 |
| 50,000 | ¥50/hour | ¥3.033492 | ¥2.430978 | ¥8.972260 |

## 本次真实研究支出

50,000个unique成功responses，共50,000次request attempts；HTTP/connection failures=0，parse failures=0。成功usage按中国区价格计算为¥8.972260。本次没有失败请求。

Input tokens=8,772,260，output tokens=50,000，prefix-cache-hit input=0；response models=deepseek-flash。

本次scan使用128 workers，live invocation wall time累计271.82s。10k control直接复用这50k中对应rows的真实responses，840次policy replay没有新增API调用；不能把所有logical policy costs加到真实支出上。

价格核对来源：[DeepSeek中国区官方pricing](https://api-docs.deepseek.com/zh-cn/quick_start/pricing/)。按response usage与timestamp计算，不是账户invoice。10k没有单独live scan，policy replay也没有测live API latency；不要用这些数推断10k→50k的latency scaling。

## Original-five diagnostic，单独报告

| N | Policy | Runs | Mean API cost | Mean precision | Mean recall |
| ---: | --- | ---: | ---: | ---: | ---: |
| 10,000 | Random LR direct + audit | 5 | ¥1.788464 | 94.29% | 99.00% |
| 10,000 | Random LR gate0.030 + audit | 5 | ¥1.406548 | 94.29% | 99.00% |
| 10,000 | NN LR direct + audit | 5 | ¥1.788464 | 94.29% | 99.00% |
| 10,000 | NN LR gate0.030 + audit | 5 | ¥1.215027 | 94.83% | 99.00% |
| 50,000 | Random LR direct + audit | 5 | ¥8.972260 | 96.51% | 99.60% |
| 50,000 | Random LR gate0.030 + audit | 5 | ¥2.977703 | 97.15% | 99.52% |
| 50,000 | NN LR direct + audit | 5 | ¥8.972260 | 96.51% | 99.60% |
| 50,000 | NN LR gate0.030 + audit | 5 | ¥2.418268 | 97.19% | 99.44% |

主要判断使用预先声明的100次audit summary，不选择更有利的single seed或original-five值。

## Evidence boundary与下一项实验

本轮支持对同一DBpedia film /1% /固定training1000 /threshold0.030 /固定audit条件下两个sizes的observed payoff comparison。它没有验证其他predicates、Toxic Conversations、Jigsaw、更rare的0.1% setting、Jev comparator、其他audit方法或完整cloud billing；不能宣称精确找到普适break-even boundary。

下一项最直接的检查是预先固定一个0.1% pool的protocol，比较rare程度变化是否消耗API savings。它应与继续扩展其他datasets、接入teammate Jev一起构成后续实验；本轮未启动这些额外付费scans。

## Artifacts与reproduction

- [Frozen protocol · plan.json](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-dbpedia-scale-10k-50k-p001-v1.zip)、frozen hashes（本地底稿）、[independent verification · verification.json](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-dbpedia-scale-10k-50k-p001-v1.zip)。
- [10k policy summary · policy-summary.csv](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-dbpedia-scale-10k-50k-p001-v1.zip)、[50k policy summary · policy-summary.csv](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-dbpedia-scale-10k-50k-p001-v1.zip)。
- [10k全部420次runs · policy-runs.csv](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-dbpedia-scale-10k-50k-p001-v1.zip)、[50k全部420次runs · policy-runs.csv](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-dbpedia-scale-10k-50k-p001-v1.zip)。
- [50k full-scan summary · full-scan-summary.json](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-dbpedia-scale-10k-50k-p001-v1.zip)、[10k active-compute sensitivity · compute-cost-sensitivity.json](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-dbpedia-scale-10k-50k-p001-v1.zip)、[50k active-compute sensitivity · compute-cost-sensitivity.json](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-dbpedia-scale-10k-50k-p001-v1.zip)。
- `scale_query.py prepare/embed/scan` → `evaluate_scale_query.py` → `verify_scale_query.py` → `report_scale_query.py`。50k raw cache、stage masks、training trajectories和audit looks均保留。Credentials没有写入artifacts。
