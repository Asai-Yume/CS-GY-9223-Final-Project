# Toxic Conversations: fixed-policy payoff experiment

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
| 10,000 / 7.970% | Full scan | 17.82% | 84.69% | 29.44% | 1.7145 | — | No | 1/1 |
| 10,000 / 7.970% | Random + routing + audit | 17.93% | 84.46% | 29.58% | 1.6572 | 3.34% | 0/100 | 0/100 |
| 10,000 / 7.970% | NN + routing + audit | 18.03% | 84.30% | 29.71% | 1.6245 | 5.25% | 0/100 | 0/100 |
| 49,880 / 7.941% | Full scan | 17.75% | 85.10% | 29.37% | 8.5356 | — | No | 1/1 |
| 49,880 / 7.941% | Random + routing + audit | 17.83% | 84.79% | 29.47% | 8.2401 | 3.46% | 0/100 | 0/100 |
| 49,880 / 7.941% | NN + routing + audit | 17.89% | 84.64% | 29.54% | 8.1280 | 4.78% | 0/100 | 0/100 |
| 10,000 / 1.000% | Full scan | 2.47% | 85.00% | 4.81% | 1.7182 | — | No | 1/1 |
| 10,000 / 1.000% | Random + routing + audit | 2.48% | 84.44% | 4.81% | 1.6696 | 2.83% | 0/100 | 0/100 |
| 10,000 / 1.000% | NN + routing + audit | 2.48% | 83.83% | 4.82% | 1.6311 | 5.07% | 0/100 | 0/100 |
| 40,000 / 1.000% | Full scan | 2.44% | 84.25% | 4.74% | 6.8523 | — | No | 1/1 |
| 40,000 / 1.000% | Random + routing + audit | 2.45% | 83.97% | 4.77% | 6.6202 | 3.39% | 0/100 | 0/100 |
| 40,000 / 1.000% | NN + routing + audit | 2.47% | 83.69% | 4.79% | 6.5253 | 4.77% | 0/100 | 0/100 |
| 10,000 / 0.100% | Full scan | 0.27% | 90.00% | 0.53% | 1.7192 | — | No | 1/1 |
| 10,000 / 0.100% | Random + routing + audit | 0.26% | 88.10% | 0.52% | 1.6713 | 2.78% | 0/100 | 0/100 |
| 10,000 / 0.100% | NN + routing + audit | 0.27% | 90.00% | 0.54% | 1.6381 | 4.72% | 0/100 | 0/100 |
| 40,000 / 0.100% | Full scan | 0.26% | 87.50% | 0.51% | 6.8547 | — | No | 1/1 |
| 40,000 / 0.100% | Random + routing + audit | 0.26% | 87.50% | 0.52% | 6.6178 | 3.46% | 0/100 | 0/100 |
| 40,000 / 0.100% | NN + routing + audit | 0.26% | 87.03% | 0.52% | 6.5555 | 4.36% | 0/100 | 0/100 |

Census表示最终每条row都查询了DeepSeek，即使fallback字段为False也可能发生。不达targets的cost savings只是nominal savings，不能称为在原quality要求下实现payoff。

## Standalone LR：不含 DeepSeek 帮忙修正

固定evaluation：20,000条、1,649 positives，prevalence=8.24%。它与所有query pools按row ID和normalized text分离。下表的query prevalence描述training来源；evaluation prevalence始终固定，不能把这些Precision当成rare deployment Precision。

| Query setting | Method | Training positives平均 | Fit成功 | LR Precision | LR Recall | LR F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| natural/10k | Random | 368.2 | 5/5 | 15.04% (5/5) | 76.33% (5/5) | 25.12% |
| natural/10k | NN | 428.0 | 5/5 | 16.22% (5/5) | 71.62% (5/5) | 26.45% |
| natural/all-train | Random | 385.8 | 5/5 | 15.02% (5/5) | 76.76% (5/5) | 25.12% |
| natural/all-train | NN | 465.8 | 5/5 | 16.02% (5/5) | 72.08% (5/5) | 26.21% |
| p1pct/10k | Random | 351.0 | 5/5 | 14.37% (5/5) | 76.11% (5/5) | 24.17% |
| p1pct/10k | NN | 401.6 | 5/5 | 15.52% (5/5) | 72.59% (5/5) | 25.57% |
| p1pct/40k | Random | 348.4 | 5/5 | 14.32% (5/5) | 75.91% (5/5) | 24.10% |
| p1pct/40k | NN | 428.4 | 5/5 | 15.01% (5/5) | 70.05% (5/5) | 24.71% |
| p0p1pct/10k | Random | 345.8 | 5/5 | 14.30% (5/5) | 75.73% (5/5) | 24.06% |
| p0p1pct/10k | NN | 395.6 | 5/5 | 15.23% (5/5) | 72.73% (5/5) | 25.17% |
| p0p1pct/40k | Random | 343.6 | 5/5 | 14.29% (5/5) | 75.80% (5/5) | 24.04% |
| p0p1pct/40k | NN | 409.4 | 5/5 | 14.98% (5/5) | 68.55% (5/5) | 24.58% |

One-class runs没有可训练的LR，standalone值记N/A；其full-fallback费用与最终输出仍包含在主表。Precision没有任何predicted positives时也记N/A；表中显示各metric的有效models分母。

## Cost breakdown

| Setting | Method | Training CNY | Routing CNY | Audit CNY | Fallback CNY | Sampler seconds | Fit + query inference seconds |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| natural/10k | Random | 0.1703 | 1.4837 | 0.0032 | 0.0000 | 0.002 | 0.010 |
| natural/10k | NN | 0.1947 | 1.4250 | 0.0048 | 0.0000 | 0.207 | 0.011 |
| natural/all-train | Random | 0.1718 | 8.0527 | 0.0156 | 0.0000 | 0.009 | 0.029 |
| natural/all-train | NN | 0.2005 | 7.9059 | 0.0216 | 0.0000 | 1.337 | 0.026 |
| p1pct/10k | Random | 0.1720 | 1.4950 | 0.0027 | 0.0000 | 0.002 | 0.009 |
| p1pct/10k | NN | 0.1941 | 1.4323 | 0.0047 | 0.0000 | 0.214 | 0.011 |
| p1pct/40k | Random | 0.1721 | 6.4358 | 0.0122 | 0.0000 | 0.008 | 0.023 |
| p1pct/40k | NN | 0.1980 | 6.3101 | 0.0172 | 0.0000 | 1.002 | 0.020 |
| p0p1pct/10k | Random | 0.1721 | 1.4966 | 0.0026 | 0.0000 | 0.002 | 0.009 |
| p0p1pct/10k | NN | 0.1947 | 1.4390 | 0.0043 | 0.0000 | 0.216 | 0.011 |
| p0p1pct/40k | Random | 0.1723 | 6.4329 | 0.0126 | 0.0000 | 0.008 | 0.024 |
| p0p1pct/40k | NN | 0.2016 | 6.3381 | 0.0158 | 0.0000 | 0.971 | 0.019 |

Local seconds不包含真实API等待；offline replay walltime不能当作线上proxy latency。Embeddings的cold timing保存于各setting的embedding-config.json；rare pools复用row vectors时明确标为cold time未独立测量。

## 实际运行记录与边界

- 本dataset取得49,880条unique records的真实labels；成功响应API cost合计约¥8.5356。不同settings共享cache，不把表中各policy costs相加当账单。
- API attempts=49,881，HTTP failures=0，parse failures=1。
- HTTP失败若无usage，其实际billing仍unknown；保守预留见live-invocation ledger，不擅自写成0。
- Proxy cost回放采用已记录的per-row token usage和prefix-cache命中；独立live运行时的cache pattern与latency可能不同。
- 中国区price来源：[DeepSeek官方价目](https://api-docs.deepseek.com/zh-cn/quick_start/pricing/)，核对日期2026-12-09。金额是usage valuation，不是provider invoice。
- Primary task definition、routing threshold、LR、sampler均未根据quality结果调参；本轮只比较固定budget1,000。
- 共享records的settings不是独立replications；重复audit也不是100个独立训练models。
- Jev未接入；需要组员的同row /同predicate outputs与usage。没有用另一个model冒充Jev。
- 未完成完整local monetary billing、live proxy latency或系统性audit false-acceptance /coverage验证。
- 保留1条primary格式异常：原comment为`Read below.`，模型要求补充内容。按记录的format-repair policy，仅为该异常加明确的literal-comment边界，重试一次；system prompt /model /decoding不变，没有读取reference label。额外cost¥0.000148，原响应和retry响应均保存，两次费用均进入该row的policy cost。
- 实际successful HTTP responses=49,881；resolved format-error rows=1。原parse failure仍保留计数。
- 数据来自[MTEB Toxic Conversations](https://huggingface.co/datasets/mteb/toxic_conversations_50k)，固定revision3969dd5d574dfe3a2427e3a544b64ee8dcaf9936，CC-BY-4.0。源头是Civil Comments /2019 Jigsaw unintended-bias task，不等同于计划中的Wikipedia Jigsaw threat task。
- 原train50,000条去重后49,880条；natural large用全部unique records。Controlled rare large用40k，避免重复rows或借用evaluation数据凑50k。
- Public benchmark pool是本轮独立固定的，尚未确认与组员Jev使用的rows一致。

## 为什么这里不能报告达标 payoff

当前prompt /DeepSeek配置在natural49,880上的Full scan Precision=17.75%，Recall=85.10%，本身不满足原targets。六组setting里的Random /NN final outputs也都不达targets。

40k /0.1% pool只有40个reference positives，但DeepSeek返回yes的有13,624条（34.06%）。Training positives在本实验中指已查询的DeepSeek yes，不等于reference positives；不能把NN找到更多oracle positives解读为找到了同样多的真实toxic examples。

数据核验已确认row IDs /原text /reference labels正确对齐。少量error examples提示分类边界与reference标注可能有分歧，但本轮没有用这些样本修改prompt或reference labels，也没有证明分歧的唯一成因。Audit确认的是相对DeepSeek的结果，无法据此保证reference-level quality。这组结果定位的是当前oracle configuration的限制，不是对所有toxicity models的结论。

## 文件与核验

- [Row-level结果与arrays · 实验文件](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-toxic-conversations-payoff-v1.zip)
- [Independent verification · verification.json](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-toxic-conversations-payoff-v1.zip)
- [Quality /cost图 · quality-cost.png](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-toxic-conversations-payoff-v1.zip)
Verification逐条重算request identity、token usage /CNY、LR coefficients对应的predictions、standalone metrics、audit row selection、final outputs及互斥stage costs。
