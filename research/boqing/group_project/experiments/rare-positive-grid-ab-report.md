# Rare positives：prevalence curve与discovery A/B

本轮新增0.5% /0.2% /0.05%各10k /50k setting；原1% /0.1%的Random /NN结果直接引用。Query-guided在全部10个settings补上相同budget /routing /audit对照。

新增4620次policy replay和110条training trajectories：实际LR fits=99，one-class failures=11；合并旧1680次results，共6300个unique policy cells。所有failures保留。

## Experiment A：prevalence与payoff

N保持10k /50k；reference prevalence依次为1%、0.5%、0.2%、0.1%、0.05%。固定training1000、initial100、batch10、20% exploration、MiniLM、balanced LR C10、routing threshold0.030与原audit，precision /recall targets仍各90%。这里的prevalence来自dataset reference，DeepSeek yes rate可以不同。

下面是完整pipeline的mean。只有reference precision /recall都达标的runs，才具备quality-constrained payoff的前提。低cost但quality失败的cell不计winner；100次replay是5个training seeds各20个audit draws，不是100个独立queries。

| N | Prevalence | Sampler | Mean API cost | Nominal savings | Mean precision | Mean recall | Reference passes | Census |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 10,000 | 1.00% | Random | ¥1.261685 | 29.45% | 94.83% | 99.00% | 100/100 | 0/100 |
| 10,000 | 1.00% | NN | ¥1.318709 | 26.27% | 94.62% | 99.00% | 100/100 | 0/100 |
| 10,000 | 1.00% | Query-guided | ¥1.252919 | 29.94% | 94.78% | 99.00% | 100/100 | 0/100 |
| 50,000 | 1.00% | Random | ¥2.512183 | 72.00% | 97.17% | 99.50% | 100/100 | 0/100 |
| 50,000 | 1.00% | NN | ¥2.418188 | 73.05% | 97.13% | 99.42% | 100/100 | 0/100 |
| 50,000 | 1.00% | Query-guided | ¥2.884566 | 67.85% | 97.14% | 99.60% | 100/100 | 0/100 |
| 10,000 | 0.50% | Random | ¥1.665537 | 6.86% | 89.26% | 98.00% | 9/100 | 59/100 |
| 10,000 | 0.50% | NN | ¥1.482366 | 17.10% | 89.44% | 98.00% | 21/100 | 0/100 |
| 10,000 | 0.50% | Query-guided | ¥1.488416 | 16.76% | 89.44% | 98.00% | 21/100 | 0/100 |
| 50,000 | 0.50% | Random | ¥4.674032 | 47.91% | 93.95% | 98.95% | 100/100 | 0/100 |
| 50,000 | 0.50% | NN | ¥3.892417 | 56.62% | 94.11% | 99.30% | 100/100 | 0/100 |
| 50,000 | 0.50% | Query-guided | ¥4.253051 | 52.60% | 94.30% | 99.60% | 100/100 | 0/100 |
| 10,000 | 0.20% | Random | ¥1.788461 | 0.00% | 76.00% | 95.00% | 0/100 | 100/100 |
| 10,000 | 0.20% | NN | ¥1.788461 | 0.00% | 76.00% | 95.00% | 0/100 | 100/100 |
| 10,000 | 0.20% | Query-guided | ¥1.788461 | 0.00% | 76.00% | 95.00% | 0/100 | 100/100 |
| 50,000 | 0.20% | Random | ¥8.652674 | 3.57% | 84.84% | 98.79% | 0/100 | 84/100 |
| 50,000 | 0.20% | NN | ¥8.013406 | 10.70% | 85.10% | 98.82% | 0/100 | 55/100 |
| 50,000 | 0.20% | Query-guided | ¥6.987795 | 22.13% | 85.77% | 99.00% | 0/100 | 0/100 |
| 10,000 | 0.10% | Random | ¥1.788534 | 0.00% | 62.50% | 100.00% | 0/100 | 100/100 |
| 10,000 | 0.10% | NN | ¥1.788534 | 0.00% | 62.50% | 100.00% | 0/100 | 100/100 |
| 10,000 | 0.10% | Query-guided | ¥1.788534 | 0.00% | 62.50% | 100.00% | 0/100 | 100/100 |
| 50,000 | 0.10% | Random | ¥8.973452 | 0.00% | 73.53% | 100.00% | 0/100 | 100/100 |
| 50,000 | 0.10% | NN | ¥8.973452 | 0.00% | 73.53% | 100.00% | 0/100 | 100/100 |
| 50,000 | 0.10% | Query-guided | ¥8.817223 | 1.74% | 73.87% | 100.00% | 0/100 | 90/100 |
| 10,000 | 0.05% | Random | ¥1.788639 | 0.00% | 45.45% | 100.00% | 0/100 | 100/100 |
| 10,000 | 0.05% | NN | ¥1.788639 | 0.00% | 45.45% | 100.00% | 0/100 | 100/100 |
| 10,000 | 0.05% | Query-guided | ¥1.788639 | 0.00% | 45.45% | 100.00% | 0/100 | 100/100 |
| 50,000 | 0.05% | Random | ¥8.973462 | 0.00% | 58.14% | 100.00% | 0/100 | 100/100 |
| 50,000 | 0.05% | NN | ¥8.973462 | 0.00% | 58.14% | 100.00% | 0/100 | 100/100 |
| 50,000 | 0.05% | Query-guided | ¥8.973462 | 0.00% | 58.14% | 100.00% | 0/100 | 100/100 |

[Prevalence and discovery comparison · prevalence-discovery-ab.png](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-rare-positive-grid-ab-v1.zip)

## Experiment B：Query-guided与NN的paired comparison

沿用原8句film /hard-negative descriptions和原query embeddings，每batch4个film-query candidates、4个hard-negative-query candidates、2个random，diversity penalty0.15。Samplers共享相同initial100和training budget；new query descriptions、AI/human curation、per-method threshold tuning都未加入。

表中delta=Query-guided API cost减NN API cost，负数表示Query-guided的API cost更低。Paired-seed wins先对同一个training seed的20次audit取均值再比较；不把100个相关audit draws当独立statistical samples。没有做显著性或population最优声明。

| N | Prevalence | Mean API delta QG−NN | QG lower-cost seeds /5 | QG reference passes | NN reference passes | Interpretation |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 10,000 | 1.00% | ¥-0.065790 | 4/5 | 100/100 | 100/100 | Both all-runs feasible; compare API costs |
| 50,000 | 1.00% | ¥+0.466378 | 0/5 | 100/100 | 100/100 | Both all-runs feasible; compare API costs |
| 10,000 | 0.50% | ¥+0.006050 | 0/5 | 21/100 | 21/100 | At least one method has reference-quality failures |
| 50,000 | 0.50% | ¥+0.360635 | 2/5 | 100/100 | 100/100 | Both all-runs feasible; compare API costs |
| 10,000 | 0.20% | ¥+0.000000 | 0/5 | 0/100 | 0/100 | At least one method has reference-quality failures |
| 50,000 | 0.20% | ¥-1.025611 | 4/5 | 0/100 | 0/100 | At least one method has reference-quality failures |
| 10,000 | 0.10% | ¥+0.000000 | 0/5 | 0/100 | 0/100 | At least one method has reference-quality failures |
| 50,000 | 0.10% | ¥-0.156229 | 5/5 | 0/100 | 0/100 | At least one method has reference-quality failures |
| 10,000 | 0.05% | ¥+0.000000 | 0/5 | 0/100 | 0/100 | At least one method has reference-quality failures |
| 50,000 | 0.05% | ¥+0.000000 | 0/5 | 0/100 | 0/100 | At least one method has reference-quality failures |

## 主要发现

- 50k /1%与0.5%：三种gate pipelines的100/100 runs均满足reference precision /recall targets。NN的API savings分别73.05%与56.62%，Random为72.00%与47.91%，Query-guided为67.85%与52.60%。本次固定policy下NN的mean API cost最低，但没有证明NN在所有queries或各方法最优threshold下都最好。
- 50k /0.2%：Query-guided的nominal API savings为22.13%，高于NN的10.70%和Random的3.57%；然而三者reference passes均0/100。Query-guided mean precision仅85.77%，不能据此宣布quality-constrained payoff。
- 50k /0.1%：Query-guided只剩1.74% nominal savings，90/100 runs census，reference passes为0。0.05%的三种methods全部census、0 savings。
- 10k /0.5%：Random /NN /Query-guided仅9/21/21个runs达标（各100次）。虽然有nominal savings，但未稳定满足targets。1%的10k三种方法均达标，Random与Query-guided的mean API cost又低于NN。
- 因此本轮定位的是tested settings之间的变化，不是一个精确、普适的break-even prevalence。更好的positive discovery有时改善API cost，但必须连同routing、audit和oracle reference quality一起判断。

## Full-scan baseline：oracle本身是否达标

| N | Prevalence | API cost | TP | FP | FN | Precision | Recall | Both targets |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 10,000 | 1.00% | ¥1.788464 | 99 | 6 | 1 | 94.29% | 99.00% | True |
| 50,000 | 1.00% | ¥8.972260 | 498 | 18 | 2 | 96.51% | 99.60% | True |
| 10,000 | 0.50% | ¥1.788198 | 49 | 6 | 1 | 89.09% | 98.00% | False |
| 50,000 | 0.50% | ¥8.972500 | 249 | 18 | 1 | 93.26% | 99.60% | True |
| 10,000 | 0.20% | ¥1.788461 | 19 | 6 | 1 | 76.00% | 95.00% | False |
| 50,000 | 0.20% | ¥8.973258 | 99 | 18 | 1 | 84.62% | 99.00% | False |
| 10,000 | 0.10% | ¥1.788534 | 10 | 6 | 0 | 62.50% | 100.00% | False |
| 50,000 | 0.10% | ¥8.973452 | 50 | 18 | 0 | 73.53% | 100.00% | False |
| 10,000 | 0.05% | ¥1.788639 | 5 | 6 | 0 | 45.45% | 100.00% | False |
| 50,000 | 0.05% | ¥8.973462 | 25 | 18 | 0 | 58.14% | 100.00% | False |

50k的FP在五个prevalence settings中均为18，TP随reference prevalence降低；例如0.05%只有25 TP，precision=25/(25+18)=58.14%。新增25条negatives没有带来额外FP。当前oracle-relative audit约束与DeepSeek的一致性，不能为DeepSeek和dataset reference之间的disagreement提供纠错保证。因此full fallback也不保证reference quality。

## Discovery与cost components

Training positives按已查询DeepSeek yes计算，并非reference films数量。它衡量discovery yield，不直接决定payoff。下面均为primary gate runs的mean；不同stages的row masks互斥，已支付的label复用，不重复计费。

| N | Prevalence | Sampler | Training positives /1,000 | Training ¥ | Routing ¥ | Audit ¥ | Fallback ¥ |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 10,000 | 1.00% | Random | 9.0 | 0.179073 | 0.139493 | 0.943118 | 0.000000 |
| 10,000 | 1.00% | NN | 89.4 | 0.175601 | 0.101823 | 1.041285 | 0.000000 |
| 10,000 | 1.00% | Query-guided | 103.0 | 0.171804 | 0.136658 | 0.944456 | 0.000000 |
| 50,000 | 1.00% | Random | 10.2 | 0.179136 | 0.688080 | 1.644967 | 0.000000 |
| 50,000 | 1.00% | NN | 212.0 | 0.176440 | 0.602707 | 1.639040 | 0.000000 |
| 50,000 | 1.00% | Query-guided | 257.0 | 0.172634 | 1.189678 | 1.522253 | 0.000000 |
| 10,000 | 0.50% | Random | 5.2 | 0.179052 | 0.095083 | 1.391402 | 0.000000 |
| 10,000 | 0.50% | NN | 40.4 | 0.174630 | 0.084010 | 1.223726 | 0.000000 |
| 10,000 | 0.50% | Query-guided | 54.0 | 0.171494 | 0.117475 | 1.199447 | 0.000000 |
| 50,000 | 0.50% | Random | 5.6 | 0.179168 | 0.469849 | 4.025015 | 0.000000 |
| 50,000 | 0.50% | NN | 96.6 | 0.175794 | 0.643076 | 3.073546 | 0.000000 |
| 50,000 | 0.50% | Query-guided | 171.6 | 0.172337 | 1.224039 | 2.856675 | 0.000000 |
| 10,000 | 0.20% | Random | 2.0 | 0.179082 | 0.033137 | 1.576242 | 0.000000 |
| 10,000 | 0.20% | NN | 13.0 | 0.174371 | 0.051880 | 1.240246 | 0.321964 |
| 10,000 | 0.20% | Query-guided | 24.0 | 0.172067 | 0.147848 | 1.468546 | 0.000000 |
| 50,000 | 0.20% | Random | 3.0 | 0.179251 | 0.286409 | 6.428063 | 1.758952 |
| 50,000 | 0.20% | NN | 22.4 | 0.176640 | 0.268552 | 5.809158 | 1.759057 |
| 50,000 | 0.20% | Query-guided | 83.2 | 0.172306 | 1.073887 | 5.741602 | 0.000000 |
| 10,000 | 0.10% | Random | 1.6 | 0.179041 | 0.021797 | 1.587696 | 0.000000 |
| 10,000 | 0.10% | NN | 7.2 | 0.175108 | 0.035109 | 1.256331 | 0.321986 |
| 10,000 | 0.10% | Query-guided | 15.0 | 0.171830 | 0.134723 | 1.481981 | 0.000000 |
| 50,000 | 0.10% | Random | 1.6 | 0.179201 | 0.138421 | 6.896855 | 1.758975 |
| 50,000 | 0.10% | NN | 13.0 | 0.177609 | 0.206304 | 6.830453 | 1.759086 |
| 50,000 | 0.10% | Query-guided | 47.2 | 0.172245 | 0.983178 | 7.661800 | 0.000000 |
| 10,000 | 0.05% | Random | 0.8 | 0.179064 | 0.013900 | 0.951706 | 0.643969 |
| 10,000 | 0.05% | NN | 3.8 | 0.176970 | 0.023458 | 0.944058 | 0.644152 |
| 10,000 | 0.05% | Query-guided | 10.0 | 0.172129 | 0.124854 | 1.491656 | 0.000000 |
| 50,000 | 0.05% | Random | 1.0 | 0.179183 | 0.085340 | 5.191123 | 3.517816 |
| 50,000 | 0.05% | NN | 3.0 | 0.178575 | 0.035456 | 5.241475 | 3.517956 |
| 50,000 | 0.05% | Query-guided | 28.0 | 0.172189 | 0.649492 | 8.151780 | 0.000000 |

Census表示该run最终查询了所有rows。它可能由audit一路读到100%造成，此时remaining fallback labels可以为0；不能仅凭fallback阶段费用为0就声称避免了Full scan。Audit在census时通过也不表示获得了savings。

## Direct proxy control与local overhead

保留direct score0.5 +同audit作为execution control。它与gate0.030使用同一个trained model；以下是direct control，不与gate的quality混写。

| N | Prevalence | Sampler | Direct nominal savings | Reference passes /100 | Census /100 |
| ---: | ---: | --- | ---: | ---: | ---: |
| 10,000 | 1.00% | Random | 0.00% | 100 | 100 |
| 10,000 | 1.00% | NN | 1.62% | 100 | 91 |
| 10,000 | 1.00% | Query-guided | 5.52% | 100 | 80 |
| 50,000 | 1.00% | Random | 0.00% | 100 | 100 |
| 50,000 | 1.00% | NN | 0.00% | 100 | 100 |
| 50,000 | 1.00% | Query-guided | 0.00% | 100 | 100 |
| 10,000 | 0.50% | Random | 0.00% | 0 | 100 |
| 10,000 | 0.50% | NN | 2.35% | 2 | 87 |
| 10,000 | 0.50% | Query-guided | 18.09% | 5 | 0 |
| 50,000 | 0.50% | Random | 0.00% | 100 | 100 |
| 50,000 | 0.50% | NN | 0.00% | 100 | 100 |
| 50,000 | 0.50% | Query-guided | 0.00% | 100 | 100 |
| 10,000 | 0.20% | Random | 0.00% | 0 | 100 |
| 10,000 | 0.20% | NN | 0.00% | 0 | 100 |
| 10,000 | 0.20% | Query-guided | 0.00% | 0 | 100 |
| 50,000 | 0.20% | Random | 0.00% | 0 | 100 |
| 50,000 | 0.20% | NN | 0.00% | 0 | 100 |
| 50,000 | 0.20% | Query-guided | 0.00% | 0 | 100 |
| 10,000 | 0.10% | Random | 0.00% | 0 | 100 |
| 10,000 | 0.10% | NN | 0.00% | 0 | 100 |
| 10,000 | 0.10% | Query-guided | 0.00% | 0 | 100 |
| 50,000 | 0.10% | Random | 0.00% | 0 | 100 |
| 50,000 | 0.10% | NN | 0.00% | 0 | 100 |
| 50,000 | 0.10% | Query-guided | 0.00% | 0 | 100 |
| 10,000 | 0.05% | Random | 0.00% | 0 | 100 |
| 10,000 | 0.05% | NN | 0.00% | 0 | 100 |
| 10,000 | 0.05% | Query-guided | 0.00% | 0 | 100 |
| 50,000 | 0.05% | Random | 0.00% | 0 | 100 |
| 50,000 | 0.05% | NN | 0.00% | 0 | 100 |
| 50,000 | 0.05% | Query-guided | 0.00% | 0 | 100 |

Local timings是本机cache replay测量，非live deployment latency。Samplers、LR fit/predict与audit分别记录；Query-guided额外的全pool query scoring按每个query一次计入下表。Embedding vectors复用，但deployment cost不因此为零；此次没有重新测完整cold embedding，也没有真实hardware monetary bill或query-description design labor价格。

| N | Prevalence | Sampler | Sampler seconds | Fit+predict seconds | Audit seconds | QG scoring once/query seconds |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 10,000 | 1.00% | Random | 0.0023 | 0.0094 | 0.0030 | 0.0000 |
| 10,000 | 1.00% | NN | 0.0922 | 0.0073 | 0.0033 | 0.0000 |
| 10,000 | 1.00% | Query-guided | 0.3374 | 0.0090 | 0.0030 | 0.0450 |
| 50,000 | 1.00% | Random | 0.0096 | 0.0218 | 0.0043 | 0.0000 |
| 50,000 | 1.00% | NN | 0.8955 | 0.0210 | 0.0044 | 0.0000 |
| 50,000 | 1.00% | Query-guided | 1.6987 | 0.0229 | 0.0040 | 0.0109 |
| 10,000 | 0.50% | Random | 0.0022 | 0.0060 | 0.0035 | 0.0000 |
| 10,000 | 0.50% | NN | 0.0596 | 0.0070 | 0.0034 | 0.0000 |
| 10,000 | 0.50% | Query-guided | 0.3188 | 0.0073 | 0.0034 | 0.0032 |
| 50,000 | 0.50% | Random | 0.0098 | 0.0201 | 0.0062 | 0.0000 |
| 50,000 | 0.50% | NN | 0.5549 | 0.0209 | 0.0054 | 0.0000 |
| 50,000 | 0.50% | Query-guided | 1.7316 | 0.0209 | 0.0053 | 0.0114 |
| 10,000 | 0.20% | Random | 0.0023 | 0.0069 | 0.0040 | 0.0000 |
| 10,000 | 0.20% | NN | 0.0396 | 0.0059 | 0.0028 | 0.0000 |
| 10,000 | 0.20% | Query-guided | 0.3347 | 0.0080 | 0.0033 | 0.0032 |
| 50,000 | 0.20% | Random | 0.0107 | 0.0147 | 0.0060 | 0.0000 |
| 50,000 | 0.20% | NN | 0.2605 | 0.0165 | 0.0060 | 0.0000 |
| 50,000 | 0.20% | Query-guided | 1.7454 | 0.0224 | 0.0071 | 0.0108 |
| 10,000 | 0.10% | Random | 0.0024 | 0.0087 | 0.0042 | 0.0000 |
| 10,000 | 0.10% | NN | 0.0326 | 0.0063 | 0.0031 | 0.0000 |
| 10,000 | 0.10% | Query-guided | 0.3543 | 0.0076 | 0.0036 | 0.0032 |
| 50,000 | 0.10% | Random | 0.0106 | 0.0172 | 0.0068 | 0.0000 |
| 50,000 | 0.10% | NN | 0.2188 | 0.0170 | 0.0065 | 0.0000 |
| 50,000 | 0.10% | Query-guided | 1.7634 | 0.0220 | 0.0072 | 0.0124 |
| 10,000 | 0.05% | Random | 0.0022 | 0.0038 | 0.0024 | 0.0000 |
| 10,000 | 0.05% | NN | 0.0166 | 0.0053 | 0.0022 | 0.0000 |
| 10,000 | 0.05% | Query-guided | 0.3328 | 0.0067 | 0.0034 | 0.0032 |
| 50,000 | 0.05% | Random | 0.0109 | 0.0141 | 0.0050 | 0.0000 |
| 50,000 | 0.05% | NN | 0.1348 | 0.0119 | 0.0051 | 0.0000 |
| 50,000 | 0.05% | Query-guided | 1.7323 | 0.0216 | 0.0077 | 0.0107 |

## 实际新增支出与verification

实际仅新增25条non-film records的DeepSeek non-thinking responses：25次success，HTTP /parse failures均0，successful usage valuation¥0.004492。其余50,450条unique responses按exact-request cache复用。没有重新实时扫描十个pools，也没有将6,300次logical policy costs相加成真实账单。全部policy replay新增API calls=0。费用为历史response usage对应的中国区valuation，不是provider invoice。

Verification通过：50,475条real responses；4,620个新policy runs逐row masks /cost /output /quality与audit bounds复算；旧1,680个results的frozen hashes不变；110条trajectories的unqueried-label perturbation checks通过；新25条records与此前90,550条used records无ID /normalized text /title overlap。

Original-five与primary repeated-audit results在CSV中通过audit_group分开。所有one-class failures、quality failures、census runs均保留；没有按最便宜seed或成功runs筛选报告。

## 解释边界与后续A/B

- 这是一个DBpedia film workload的controlled sensitivity：10k nested在50k中，不同prevalence的positives和negatives也按规则nested，结果高度相关。不是五个独立datasets。
- Gate0.030源于之前的NN development selection，本轮对所有samplers固定同一gate，回答固定execution policy下的discovery A/B；不是各method经相同tuning budget优化后的最优比较。Raw LR score不是calibrated confidence。
- Query-guided使用既有film /hard-negative descriptions，属于simplified candidate；没有加入simulated human curated100，也没有调用DeepSeek做curator。DeepSeek仍只提供row labels。
- Reference labels只用于pool construction和evaluation；sampling /training /audit只访问相应已查询oracle labels。不能通过改reference labels消除FP来挽救quality。
- 下一项建议先做training budget1,000 vs2,000：固定其他条件，检查更多training是否足以减少routing /audit费用，最后是否真的抵消新增training cost。该A/B尚未运行。
- 对极rare settings，应单独检查现有18个oracle-reference disagreements及baseline quality。若后续改oracle /prompt，必须作为新development branch，对Full scan和proxy同时更换，再用新的data确认；不能把本轮失败覆盖掉。
- Toxic Conversations、Jigsaw、Jev待接入；本轮不声称跨dataset有效。

## 可复现文件

- [Frozen plan](../rare-positive-ab-plan.md)
- Frozen protocol / source / inputs hashes（本地底稿）
- [Verification · verification.json](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-rare-positive-grid-ab-v1.zip)
- [All120 summary groups · grid-summary.csv](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-rare-positive-grid-ab-v1.zip)
- [All6,300 unique policy cells · grid-runs.csv](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-rare-positive-grid-ab-v1.zip)
- [Paired-seed discovery comparison · paired-discovery-comparison.json](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-rare-positive-grid-ab-v1.zip)
- [New25 real-response ledger · supplemental-scan-summary.json](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-rare-positive-grid-ab-v1.zip)
- [Figure PDF · prevalence-discovery-ab.pdf](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-rare-positive-grid-ab-v1.zip)
