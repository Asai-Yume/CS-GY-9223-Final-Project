# 0.1% positives：固定policy的rarity sensitivity

日期：2026-12-08。完成10k /50k的0.1% comparison；只新增450条DeepSeek labels，其余复用同一request configuration的真实responses。

## 核心问题与本轮结论

只将reference prevalence从1%降至0.1%，N、training budget1000、samplers、embeddings、LR C10、routing threshold0.030、audit与quality targets保持不变，原来的API savings是否还能保留，而且是否仍满足precision /recall≥90%？

- N=10,000：NN gate nominal API savings=0.00%，mean precision=62.50%、recall=100.00%，reference targets通过0/100；Full scan precision=62.50%、recall=100.00%。
- N=50,000：NN gate nominal API savings=0.00%，mean precision=73.53%、recall=100.00%，reference targets通过0/100；Full scan precision=73.53%、recall=100.00%。

**Quality-constrained payoff要求cost和quality同时成立。** 某方法即使便宜，只要未达到reference quality targets，就不能计为与达标方案等价的savings。本轮未为挽救结果更换oracle、prompt、threshold、training budget或audit。

## 如何只改变prevalence

保留原1% pool所有negatives，从原positives中按固定seed随机保留10 /50条films；被移除的90 /450条film slots用新non-films替换，其余records和位置保持不变。每个size有99.1%相同records；negative-class mixture按原规则保持均匀。新的450条non-films来自同一train parquet，并排除此前90,100条records的row ID、normalized title和full-text重复。

新的10k仍是新的50k的subset。Pool builder使用dataset classes控制prevalence；sampler只在选择record后获得DeepSeek label。选择replacement时没有读取DeepSeek response内容。既有1%结果已经被查看，因此本轮是dependent controlled sensitivity，不是新的independent confirmation。

Selection seed=2026120806；同一training seeds11 /23 /37 /53 /71。每个policy5个training seeds ×20 audit draws为primary，original-five另列；两sizes共840 runs。One-class runs也完整保留并按原规则full fallback，不能重新抽seed直到训练成功。

## 0.1%主要结果

| N | Policy | Mean API cost | Nominal API savings | Mean precision | Mean recall | Reference passes | Final oracle-relative passes | Census |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10,000 | Full DeepSeek scan | ¥1.788534 | 0% | 62.50% | 100.00% | 0/1 | 1/1 | 1/1 |
| 10,000 | Random LR direct + audit | ¥1.788534 | 0.00% | 62.50% | 100.00% | 0/100 | 100/100 | 100/100 |
| 10,000 | Random LR gate0.030 + audit | ¥1.788534 | 0.00% | 62.50% | 100.00% | 0/100 | 100/100 | 100/100 |
| 10,000 | NN LR direct + audit | ¥1.788534 | 0.00% | 62.50% | 100.00% | 0/100 | 100/100 | 100/100 |
| 10,000 | NN LR gate0.030 + audit | ¥1.788534 | 0.00% | 62.50% | 100.00% | 0/100 | 100/100 | 100/100 |
| 50,000 | Full DeepSeek scan | ¥8.973452 | 0% | 73.53% | 100.00% | 0/1 | 1/1 | 1/1 |
| 50,000 | Random LR direct + audit | ¥8.973452 | 0.00% | 73.53% | 100.00% | 0/100 | 100/100 | 100/100 |
| 50,000 | Random LR gate0.030 + audit | ¥8.973452 | 0.00% | 73.53% | 100.00% | 0/100 | 100/100 | 100/100 |
| 50,000 | NN LR direct + audit | ¥8.973452 | 0.00% | 73.53% | 100.00% | 0/100 | 100/100 | 100/100 |
| 50,000 | NN LR gate0.030 + audit | ¥8.973452 | 0.00% | 73.53% | 100.00% | 0/100 | 100/100 | 100/100 |

Final metrics是完整pipeline的mean，包含paid training answers、routing、audit corrections及fallback。Final oracle-relative passes统计最终output是否与DeepSeek足够一致，不是audit acceptance；本轮audit acceptance全部为0，fallback /census后才得到与Full scan相同的最终output。Audit检查针对DeepSeek answers，不能代替dataset reference evaluation；Full scan相对自己通过是定义使然。

[Rarity comparison · rarity-query-comparison.png](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-dbpedia-rarity-10k-50k-p0001-v1.zip)

## 与1%相比：同一N、同一policy

| N | Prevalence | Policy | Mean API cost | Nominal API savings | Reference passes | Mean oracle rows |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 10,000 | 1% | random gate0.030 | ¥1.261685 | 29.45% | 100/100 | 7061.9 |
| 10,000 | 1% | nearest_neighbor gate0.030 | ¥1.318709 | 26.27% | 100/100 | 7382.0 |
| 10,000 | 0.1% | random gate0.030 | ¥1.788534 | 0.00% | 0/100 | 10000.0 |
| 10,000 | 0.1% | nearest_neighbor gate0.030 | ¥1.788534 | 0.00% | 0/100 | 10000.0 |
| 50,000 | 1% | random gate0.030 | ¥2.512183 | 72.00% | 100/100 | 14080.9 |
| 50,000 | 1% | nearest_neighbor gate0.030 | ¥2.418188 | 73.05% | 100/100 | 13561.4 |
| 50,000 | 0.1% | random gate0.030 | ¥8.973452 | 0.00% | 0/100 | 50000.0 |
| 50,000 | 0.1% | nearest_neighbor gate0.030 | ¥8.973452 | 0.00% | 0/100 | 50000.0 |

## 为什么API savings消失

本轮所有可训练的gate0.030 policies，其pre-audit oracle-relative recall都低于90%。这意味着对当前frozen output而言，即使audit看到全部labels，也无法证明它满足90% recall；并非只因confidence bounds偏保守。Audit到100%后完成oracle corrections，final output回到Full scan，savings归零。另有one-class training runs直接full fallback。

| N | Sampler | Seed | Training oracle positives | Pre-audit oracle recall | Initially skipped oracle positives | Routing rows | Audit rows | Fallback additional rows |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10,000 | random | 11 | 1 | 31.25% | 11 | 36 | 8964 | 0 |
| 10,000 | random | 23 | 2 | 50.00% | 8 | 319 | 8681 | 0 |
| 10,000 | random | 37 | 2 | 37.50% | 10 | 110 | 8890 | 0 |
| 10,000 | random | 53 | 1 | 12.50% | 14 | 17 | 8983 | 0 |
| 10,000 | random | 71 | 2 | 43.75% | 9 | 133 | 8867 | 0 |
| 10,000 | nearest_neighbor | 11 | 10 | 87.50% | 2 | 306 | 8694 | 0 |
| 10,000 | nearest_neighbor | 23 | 7 | 81.25% | 3 | 172 | 8828 | 0 |
| 10,000 | nearest_neighbor | 37 | 10 | 87.50% | 2 | 262 | 8738 | 0 |
| 10,000 | nearest_neighbor | 53 | 0 | undefined: one class | — | 0 | 0 | 9000 |
| 10,000 | nearest_neighbor | 71 | 9 | 87.50% | 2 | 264 | 8736 | 0 |
| 50,000 | random | 11 | 2 | 64.71% | 24 | 1138 | 47862 | 0 |
| 50,000 | random | 23 | 1 | 23.53% | 52 | 247 | 48753 | 0 |
| 50,000 | random | 37 | 2 | 73.53% | 18 | 896 | 48104 | 0 |
| 50,000 | random | 53 | 3 | 82.35% | 12 | 1598 | 47402 | 0 |
| 50,000 | random | 71 | 0 | undefined: one class | — | 0 | 0 | 49000 |
| 50,000 | nearest_neighbor | 11 | 0 | undefined: one class | — | 0 | 0 | 49000 |
| 50,000 | nearest_neighbor | 23 | 23 | 89.71% | 7 | 1910 | 47090 | 0 |
| 50,000 | nearest_neighbor | 37 | 13 | 85.29% | 10 | 1430 | 47570 | 0 |
| 50,000 | nearest_neighbor | 53 | 21 | 85.29% | 10 | 916 | 48084 | 0 |
| 50,000 | nearest_neighbor | 71 | 8 | 88.24% | 8 | 1582 | 47418 | 0 |

共有20条training trajectories，实际LR fits=17，one-class不能训练=3。上表使用original audit draw展示逐seed来源；本轮所有primary /original draws均census，不存在挑最好audit draw的savings。

One-class之前已花费training1000，随后fallback剩余9000 /49000。其余trained runs的audit已检查全部remaining rows，因此fallback flag=true时，additional fallback labels可以是0；这不表示避免了Full scan，必须看unique oracle labels是否等于N。

## 第二个独立问题：oracle本身的reference quality

| N | Prevalence | Full-scan TP | FP | FN | Reference precision | Reference recall |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10,000 | 1% | 99 | 6 | 1 | 94.29% | 99.00% |
| 10,000 | 0.1% | 10 | 6 | 0 | 62.50% | 100.00% |
| 50,000 | 1% | 498 | 18 | 2 | 96.51% | 99.60% |
| 50,000 | 0.1% | 50 | 18 | 0 | 73.53% | 100.00% |

在50k，1%时有498 TP /18 FP；改为0.1%后只有50 TP，仍有18 FP，所以precision=50/(50+18)=73.53%。10k同样从99 TP /6 FP变成10 TP /6 FP，precision=62.5%。这次450条新增negatives没有增加FP，precision下降来自true matches更少而原FP仍在。

这里的FP是相对DBpedia reference labels的disagreement，不能未经adjudication就断言每条都没有semantic ambiguity。当前oracle-relative audit只检查与DeepSeek答案是否一致，不能把DeepSeek自身的reference disagreements修正为gold答案。因而full fallback也不再保证reference precision≥90%。

这两个问题应分别报告：proxy漏掉太多oracle positives导致census；oracle本身的reference precision不足导致最终quality infeasible。不能只增加training budget或降低threshold，就宣称已经解决两者。

## Costs与真实新增支出

| N | NN training API | Routing API | Audit API | Fallback API | Nominal total API | Cold measured active time |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10,000 | ¥0.175108 | ¥0.035109 | ¥1.256331 | ¥0.321986 | ¥1.788534 | 10.324s |
| 50,000 | ¥0.177609 | ¥0.206304 | ¥6.830453 | ¥1.759086 | ¥8.973452 | 43.414s |

实际新增450次requests，HTTP/connection failures=0，成功usage valuation=¥0.080610。49,550条旧responses通过cache-index引用，450条新responses单独保存；10k属于50k，无重复收费。840次policy replay和verification不调用API。

Deployment logical costs仍按每个policy实际需要的unique labels /tokens计算，不能因为研究阶段复用cache而记为免费。价格继续采用同日核对的[DeepSeek中国区官方pricing](https://api-docs.deepseek.com/zh-cn/quick_start/pricing/)，按response timestamp /usage计算，不是账户invoice。

本轮每个policy都census，API margin为0；额外proxy local compute没有API savings可供抵消。Cold /warm active timings与hypothetical monetary sensitivity保留在artifacts中，但没有实际hardware bill，也没有测policy live API latency；不把hypothetical rate当cloud报价。Reference quality本身也未达标，因此当前没有quality-constrained payoff。

## Original-five与局限

Original-five和primary100/policy的cost /final quality结论相同：所有runs都census，API savings=0，reference precision不达标。完整逐run records仍保留，避免将census理解成只存在少数失败seeds。

这只能说明本次controlled0.1% pool、固定training1000 /gate0.030 /oracle /audit的结果，不能推断所有0.1% tasks或所有proxy方法都失败。1%与0.1%在同一N有99.1% overlap，两个sizes又是nested；这些相关结果不能当独立replications或用于精确定位break-even prevalence。

后续若改变threshold、training budget、discovery或oracle，需要单独记录新的development experiment并保留当前negative result。当前实验没有加入simulated human curation；历史human-curation diagnostic由Codex代替人阅读挑选，不是DeepSeek-based selector，也不是真实human-participant study。

## Artifacts与reproduction

- [Protocol · plan.json](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-dbpedia-rarity-10k-50k-p0001-v1.zip)、frozen files（本地底稿）、[verification · verification.json](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-dbpedia-rarity-10k-50k-p0001-v1.zip)。
- [10k全部runs · policy-runs.csv](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-dbpedia-rarity-10k-50k-p0001-v1.zip)、[50k全部runs · policy-runs.csv](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-dbpedia-rarity-10k-50k-p0001-v1.zip)、cache provenance index（本地底稿）。
- [10k summary · policy-summary.csv](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-dbpedia-rarity-10k-50k-p0001-v1.zip)、[50k summary · policy-summary.csv](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-dbpedia-rarity-10k-50k-p0001-v1.zip)、[450条新增scan · supplemental-scan-summary.json](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-dbpedia-rarity-10k-50k-p0001-v1.zip)。
- `rarity_query.py prepare/embed/freeze/scan/evaluate` → `verify_rarity_query.py` → `report_rarity_query.py`。已有完整cache时scan不会新增调用；evaluate /verify /report始终只读cache。旧1% artifacts与其frozen source保持不变。
