# Fresh-query confirmation：固定threshold0.030

日期：2026-12-08。已完成新10k DBpedia film query的真实DeepSeek full scan、固定LR policies与独立provenance检查。

**预设NN candidate：mean API cost¥1.019001，相对本pool Full scan¥1.794699的savings为43.22%。** 在这个fresh query上仍观察到API-only savings，并且全部runs达到reference quality targets。

## 本轮究竟验证什么

从官方test split中建立全新10k rows /100 reference films /1% pool，固定negative-class mixture。按row ID、NFKC/case/whitespace-normalized完整text或title排除旧10k development、100-row smoke、已用20k evaluation以及pool内部重复。与这30,100条此前使用的records没有上述重复。

冻结的是query-specific training/execution policy：NN、training1000、initial100、batch10、20% random exploration、frozen MiniLM、balanced LR C10、routing gate0.030和原audit。每个新query内重新获取有成本的training labels并训练LR；不是把旧LR weights直接当作可迁移模型。

Full scan、Random/direct、Random/gate0.030、NN/direct、NN/gate0.030全部在看新oracle结果前声明。Main summary是每个sampler5个model seeds、每个model20次audit，共100runs/policy；original audit_seed=model_seed的5次另列。阈值、C、sampler、budget、prompt均未根据fresh结果修改。

## 主要结果：同一fresh pool

| Policy | Mean API cost | API savings | Mean precision | Mean recall | Reference target passes | Audit passes | Census |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full DeepSeek scan | ¥1.794699 | 0% | 98.04% | 100.00% | 1/1 | — | 1/1 |
| Random LR direct + audit | ¥1.794699 | 0.00% | 98.04% | 100.00% | 100/100 | 0/100 | 100/100 |
| Random LR gate0.030 + audit | ¥1.297798 | 27.69% | 98.03% | 99.57% | 100/100 | 100/100 | 0/100 |
| NN LR direct + audit | ¥1.733228 | 3.43% | 98.04% | 99.52% | 100/100 | 100/100 | 84/100 |
| NN LR gate0.030 + audit | ¥1.019001 | 43.22% | 98.04% | 100.00% | 100/100 | 100/100 | 0/100 |

Mean precision/recall是每个run的metrics平均。Final metrics属于完整pipeline，包含paid training answers、routing、audit corrections或fallback；不是standalone LR quality。Audit认证相对DeepSeek oracle，reference metrics独立报告；census可能已经用完全部labels，即使audit pass也没有API savings。

[Fresh query comparison · fresh-query-comparison.png](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-dbpedia-film-fresh-10k-p001-v1.zip)

## 选定NN gate0.030：与development比较

| Setting | Mean API cost | API savings | Mean training | Mean routing | Mean audit | Mean fallback | Mean total oracle rows |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Previous development | ¥1.021089 | 43.21% | 1000.0 | 384.4 | 4308.0 | 0.0 | 5692.4 |
| Fresh query | ¥1.019001 | 43.22% | 1000.0 | 388.8 | 4306.0 | 0.0 | 5694.8 |

Fresh NN final reference precision range：98.04%–98.04%；recall range：100.00%–100.00%。Audit在50% /80% /100%停止次数分别为100 /0 /0。

| NN model seed | Training positives | Mean routing rows | Mean audit rows | Mean API cost over20 draws | Audit pass /20 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 11 | 85 | 373.0 | 4314.0 | ¥1.017807 | 20/20 |
| 23 | 86 | 431.0 | 4285.0 | ¥1.022959 | 20/20 |
| 37 | 87 | 411.0 | 4295.0 | ¥1.020235 | 20/20 |
| 53 | 87 | 343.0 | 4329.0 | ¥1.015360 | 20/20 |
| 71 | 86 | 386.0 | 4307.0 | ¥1.018642 | 20/20 |

这是1个fresh pool上的5个训练随机seeds与重复audit，不是100个独立queries；不能凭此声称普遍稳定或验证95%coverage。旧pool和新pool的rows/token distribution不同，各自savings都以各自Full scan为分母。

## 真实支出与local overhead

本轮真正新增的Full scan成功调用为10,000条，unique response IDs=10,000；usage：input 1,754,699、output 10,000，prefix-cache-hit input 0。成功responses的API valuation为¥1.794699。

实际request attempts=10007，HTTP/connection failures=7，parse failures=0；未释放的failed-request planning reservation为¥0.021168，失败请求实际billing仍unknown。

采用重新核对的[DeepSeek中国区价格](https://api-docs.deepseek.com/zh-cn/quick_start/pricing/)和response usage /timestamps计算；不是账户invoice。420次policy replay没有新增API calls，不能将它们的logical costs相加成真实研究支出。

Full scan本次live wall time=130.21秒；fresh pool embeddings compute=9.76秒（mps）。NN sampler mean=0.0886秒，fit+predict mean=0.0072秒，audit local compute mean=0.0024秒。这些是本机phase timings，replay未测policy的live API latency。

选定NN candidate剩余API margin约¥0.775698/query，尚需覆盖local embeddings、sampler、training、routing与audit等开销。Local monetary rate未指定，不把local compute当成免费；当前结论为API-only payoff。

## Original-five diagnostic，单独报告

| Policy | Runs | Mean API cost | Mean precision | Mean recall |
| --- | ---: | ---: | ---: | ---: |
| Random LR direct + audit | 5 | ¥1.794699 | 98.04% | 100.00% |
| Random LR gate0.030 + audit | 5 | ¥1.327283 | 98.04% | 99.80% |
| NN LR direct + audit | 5 | ¥1.665474 | 97.83% | 99.20% |
| NN LR gate0.030 + audit | 5 | ¥1.019390 | 98.04% | 100.00% |

主要判断使用预先声明的100次audit summary，不混用original-five中更有利的数；0.030没有因本pool结果改变。其他datasets、N /prevalence expansion、Jev与local monetary valuation仍待完成。

## Reproduction与验证

- [Frozen plan · plan.json](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-dbpedia-film-fresh-10k-p001-v1.zip)、data manifest（本地底稿）、[oracle config · oracle-config.json](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-dbpedia-film-fresh-10k-p001-v1.zip)、[full-scan summary · full-scan-summary.json](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-dbpedia-film-fresh-10k-p001-v1.zip)。
- [全部420次policy ledger · policy-runs.csv](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-dbpedia-film-fresh-10k-p001-v1.zip)、[summary CSV · policy-summary.csv](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-dbpedia-film-fresh-10k-p001-v1.zip)、[training models · trained-models.csv](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-dbpedia-film-fresh-10k-p001-v1.zip)、trajectories（本地底稿）。
- [Verification · verification.json](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-dbpedia-film-fresh-10k-p001-v1.zip)覆盖排除重复、10k真实responses、pricing、420次stage masks /outputs /costs /metrics，以及冻结前后的source hashes。
- Scripts：`fresh_query_scan.py prepare/embed/scan` → `fresh_query_evaluate.py` → `verify_fresh_query.py` → `report_fresh_query.py`。Credentials仅用于官方API认证，不保存到artifacts。
