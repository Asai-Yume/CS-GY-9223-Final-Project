# DBpedia plant: fixed-policy payoff experiment

更新：2026-12-09。真实 Full DeepSeek scan 与 Random / NN LR comparison 已完成；保留 LR 单独效果、最终 query 效果、各阶段 cost。不是 gold-label 模拟，也没有人手挑选 training examples。

## 固定设置

- DeepSeek Flash non-thinking；每条 record一个primary yes/no request；primary task prompt在该dataset的oracle outcomes出现前固定。格式异常及额外请求单独记录。
- Random 与 NN：各5 paired seeds，training budget1,000，共享 initial100；NN每轮保留20% random exploration。
- Frozen MiniLM、LR C=10 / balanced、LR decision threshold0.5、routing threshold0.030。
- Score<0.030 暂时 No，其余未标注 rows 交给 DeepSeek；之后用原 audit。每个 model20次 audit，共100次 primary runs /method /setting；另保留 original-seed diagnostics。
- Targets仍为 reference Precision>=90%、Recall>=90%。连续 quality 与 cost照常报告；达不到 target 也不删除。Audit 的 guarantee 相对 DeepSeek，不等于 reference correctness。
- Training /routing /audit /fallback按互斥row masks计费；同一 row 在一个 policy 内只计一次。

## Final query quality 与 API cost

表中每个 proxy 值为5个training seeds ×20次audit的平均。Full scan只对应一份真实oracle输出。所有方法比较同一query pool；API cost是成功响应的usage valuation，尚未加入local compute计价。

| Setting | Method | Precision | Recall | F1 | API cost CNY | API savings | 达到P/R targets | Census |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10,000 / 1.000% | Full scan | 100.00% | 99.00% | 99.50% | 1.8827 | — | Yes | 1/1 |
| 10,000 / 1.000% | Random + routing + audit | 100.00% | 98.77% | 99.38% | 1.1928 | 36.64% | 100/100 | 0/100 |
| 10,000 / 1.000% | NN + routing + audit | 100.00% | 99.00% | 99.50% | 1.0982 | 41.67% | 100/100 | 0/100 |
| 50,000 / 1.000% | Full scan | 99.80% | 99.40% | 99.60% | 9.4218 | — | Yes | 1/1 |
| 50,000 / 1.000% | Random + routing + audit | 99.80% | 99.07% | 99.43% | 4.0595 | 56.91% | 100/100 | 20/100 |
| 50,000 / 1.000% | NN + routing + audit | 99.80% | 99.22% | 99.51% | 2.9345 | 68.85% | 100/100 | 0/100 |
| 10,000 / 0.100% | Full scan | 100.00% | 100.00% | 100.00% | 1.8839 | — | Yes | 1/1 |
| 10,000 / 0.100% | Random + routing + audit | 100.00% | 100.00% | 100.00% | 1.8839 | 0.00% | 100/100 | 100/100 |
| 10,000 / 0.100% | NN + routing + audit | 100.00% | 100.00% | 100.00% | 1.8839 | 0.00% | 100/100 | 100/100 |
| 50,000 / 0.100% | Full scan | 98.04% | 100.00% | 99.01% | 9.4248 | — | Yes | 1/1 |
| 50,000 / 0.100% | Random + routing + audit | 98.04% | 99.88% | 98.95% | 9.0668 | 3.80% | 100/100 | 80/100 |
| 50,000 / 0.100% | NN + routing + audit | 98.04% | 100.00% | 99.01% | 8.3727 | 11.16% | 100/100 | 40/100 |

Census表示最终每条row都查询了DeepSeek，即使fallback字段为False也可能发生。不达targets的cost savings只是nominal savings，不能称为在原quality要求下实现payoff。

## Standalone LR：不含 DeepSeek 帮忙修正

固定evaluation：20,000条、200 positives，prevalence=1.00%。它与所有query pools按row ID和normalized text分离。下表的query prevalence描述training来源；evaluation prevalence始终固定，不能把这些Precision当成rare deployment Precision。

| Query setting | Method | Training positives平均 | Fit成功 | LR Precision | LR Recall | LR F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| p1pct/10k | Random | 10.0 | 5/5 | 85.83% (5/5) | 83.10% (5/5) | 84.35% |
| p1pct/10k | NN | 96.0 | 5/5 | 83.62% (5/5) | 94.90% (5/5) | 88.90% |
| p1pct/50k | Random | 9.2 | 5/5 | 84.42% (5/5) | 68.70% (5/5) | 69.03% |
| p1pct/50k | NN | 371.4 | 5/5 | 81.23% (5/5) | 93.50% (5/5) | 86.92% |
| p0p1pct/10k | Random | 1.8 | 4/5 | 100.00% (3/5) | 16.50% (4/5) | 24.75% |
| p0p1pct/10k | NN | 10.0 | 5/5 | 98.78% (5/5) | 47.50% (5/5) | 64.06% |
| p0p1pct/50k | Random | 1.2 | 3/5 | 87.50% (2/5) | 5.33% (3/5) | 9.42% |
| p0p1pct/50k | NN | 12.2 | 3/5 | 95.83% (3/5) | 66.50% (3/5) | 77.63% |

One-class runs没有可训练的LR，standalone值记N/A；其full-fallback费用与最终输出仍包含在主表。Precision没有任何predicted positives时也记N/A；表中显示各metric的有效models分母。

## Cost breakdown

| Setting | Method | Training CNY | Routing CNY | Audit CNY | Fallback CNY | Sampler seconds | Fit + query inference seconds |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| p1pct/10k | Random | 0.1883 | 0.1565 | 0.8480 | 0.0000 | 0.002 | 0.009 |
| p1pct/10k | NN | 0.1775 | 0.1358 | 0.7849 | 0.0000 | 0.093 | 0.008 |
| p1pct/50k | Random | 0.1886 | 0.7779 | 3.0930 | 0.0000 | 0.010 | 0.025 |
| p1pct/50k | NN | 0.1767 | 1.1359 | 1.6219 | 0.0000 | 1.121 | 0.021 |
| p0p1pct/10k | Random | 0.1884 | 0.0284 | 1.3281 | 0.3389 | 0.002 | 0.005 |
| p0p1pct/10k | NN | 0.1790 | 0.0195 | 1.6854 | 0.0000 | 0.039 | 0.006 |
| p0p1pct/50k | Random | 0.1887 | 0.1158 | 5.0678 | 3.6944 | 0.011 | 0.013 |
| p0p1pct/50k | NN | 0.1870 | 0.2818 | 4.2096 | 3.6943 | 0.075 | 0.012 |

Local seconds不包含真实API等待；offline replay walltime不能当作线上proxy latency。Embeddings的cold timing保存于各setting的embedding-config.json；rare pools复用row vectors时明确标为cold time未独立测量。

## 实际运行记录与边界

- 本dataset取得50,450条unique records的真实labels；成功响应API cost合计约¥9.5061。不同settings共享cache，不把表中各policy costs相加当账单。
- API attempts=50,466，HTTP failures=16，parse failures=0。
- HTTP失败若无usage，其实际billing仍unknown；保守预留见live-invocation ledger，不擅自写成0。
- Proxy cost回放采用已记录的per-row token usage和prefix-cache命中；独立live运行时的cache pattern与latency可能不同。
- 中国区price来源：[DeepSeek官方价目](https://api-docs.deepseek.com/zh-cn/quick_start/pricing/)，核对日期2026-12-09。金额是usage valuation，不是provider invoice。
- Primary task definition、routing threshold、LR、sampler均未根据quality结果调参；本轮只比较固定budget1,000。
- 共享records的settings不是独立replications；重复audit也不是100个独立训练models。
- Jev未接入；需要组员的同row /同predicate outputs与usage。没有用另一个model冒充Jev。
- 未完成完整local monetary billing、live proxy latency或系统性audit false-acceptance /coverage验证。

## 文件与核验

- [Row-level结果与arrays · 实验文件](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-dbpedia-plant-payoff-v1.zip)
- [Independent verification · verification.json](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-dbpedia-plant-payoff-v1.zip)
- [Quality /cost图 · quality-cost.png](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-dbpedia-plant-payoff-v1.zip)
Verification逐条重算request identity、token usage /CNY、LR coefficients对应的predictions、standalone metrics、audit row selection、final outputs及互斥stage costs。
