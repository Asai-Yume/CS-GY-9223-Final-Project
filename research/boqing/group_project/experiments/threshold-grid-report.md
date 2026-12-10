# 每隔0.005的 threshold sweep

日期：2026-12-08。已完成24个 thresholds ×5个 frozen models ×20次 audit draws，共2,400次 cache replay；新增 API calls=0、新增 model fits=0。

**在当前 grid 与当前10k development pool 上，0.030的平均 API cost 最低：¥1.021089，比 Full scan ¥1.798081 少43.21%。** 0.025为¥1.027904，两者仅差约¥0.0068/query；不能将这一个pool上的细小差异解释成普遍最优threshold。

## 固定的 comparison

- Dense grid：0.000至0.100，step=0.005；additional controls：0.200、0.500、1.000。
- 使用此前同5个 NN discovery /training1000 /LR C10 models的固定scores与training IDs；没有重训或重新选择examples。
- 每个model使用原先相同的20个audit seeds，共100次/threshold。是同一批data上的audit randomness，不是100个独立datasets。
- 未知row的score低于threshold则暂时no，否则交给DeepSeek；保留paid training answers，再用原audit检查。
- 原5个audit checkpoints、bounds、precision/recall lower-bound targets均不变；quality certification仍相对DeepSeek oracle，reference quality另报。
- 全部replay使用已有oracle cache，cost按历史CNY token usage计算；local compute未计价，replay runtime不是live API latency。

[Threshold cost sweep · threshold-cost-sweep.png](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-dbpedia-film-10k-p001-v1.zip)

## 完整结果

每行100次audit。Total rows包括training、routing、audit与remaining fallback，不重复计数。最后三列是audit停在50%、80%、100%的次数。

| Threshold | Mean API cost | API savings | Mean total rows | Stop50 | Stop80 | Stop100 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.000 | ¥1.798081 | 0.00% | 10,000.00 | 0 | 0 | 0 |
| 0.005 | ¥1.201842 | 33.16% | 6,721.60 | 100 | 0 | 0 |
| 0.010 | ¥1.099362 | 38.86% | 6,146.40 | 100 | 0 | 0 |
| 0.015 | ¥1.060198 | 41.04% | 5,921.20 | 100 | 0 | 0 |
| 0.020 | ¥1.040207 | 42.15% | 5,807.40 | 100 | 0 | 0 |
| 0.025 | ¥1.027904 | 42.83% | 5,735.00 | 100 | 0 | 0 |
| 0.030 | ¥1.021089 | 43.21% | 5,692.40 | 100 | 0 | 0 |
| 0.035 | ¥1.150878 | 35.99% | 6,413.23 | 71 | 29 | 0 |
| 0.040 | ¥1.180303 | 34.36% | 6,573.70 | 64 | 36 | 0 |
| 0.045 | ¥1.243818 | 30.83% | 6,926.61 | 50 | 50 | 0 |
| 0.050 | ¥1.237703 | 31.17% | 6,891.11 | 51 | 49 | 0 |
| 0.055 | ¥1.245952 | 30.71% | 6,937.24 | 49 | 51 | 0 |
| 0.060 | ¥1.221196 | 32.08% | 6,800.15 | 54 | 46 | 0 |
| 0.065 | ¥1.258706 | 30.00% | 7,007.67 | 46 | 54 | 0 |
| 0.070 | ¥1.234167 | 31.36% | 6,870.95 | 51 | 49 | 0 |
| 0.075 | ¥1.247860 | 30.60% | 6,947.21 | 48 | 52 | 0 |
| 0.080 | ¥1.247427 | 30.62% | 6,944.27 | 48 | 52 | 0 |
| 0.085 | ¥1.251799 | 30.38% | 6,968.62 | 47 | 53 | 0 |
| 0.090 | ¥1.275601 | 29.06% | 7,100.27 | 42 | 58 | 0 |
| 0.095 | ¥1.318550 | 26.67% | 7,338.76 | 33 | 67 | 0 |
| 0.100 | ¥1.342431 | 25.34% | 7,470.33 | 28 | 72 | 0 |
| 0.200 | ¥1.349498 | 24.95% | 7,510.74 | 26 | 74 | 0 |
| 0.500 | ¥1.573104 | 12.51% | 8,751.33 | 1 | 67 | 32 |
| 1.000 | ¥1.798081 | 0.00% | 10,000.00 | 0 | 0 | 100 |

Threshold0已把全部unknown rows交给oracle，audit在首个checkpoint检查空区域，不产生额外calls，因此上表Stop50/80/100都为0；成本仍等于Full scan。Threshold1没有additional routing，100次都达到census且frozen pre-audit output未通过certification，最终使用full oracle结果，savings为0。

## 为什么0.035开始变贵

0.005–0.030排除区在这5个models上没有oracle positives，全部audit都在50%checkpoint通过。随着threshold升高，提前routing减少，total API cost逐步下降。

从0.030升到0.035，mean routing由384.4减到313.8，但mean audit由4,308增加到5,099.43：有些model把一个oracle positive放进了auto-no区域，100次中29次需要80%checkpoint。最终mean total rows由5,692.4增至6,413.23，API cost由¥1.0211升至¥1.1509。

0.035以后的局部起伏同时受到audit抽样与coarse checkpoints影响；不能把每个小幅波动都当作新的机制。相同随机seed在不同大小的候选区域会产生不同row permutation，本研究没有挑选有利的audit draw。

## Quality与结果边界

2,400次最终reference precision/recall均达到90%/90%；final quality可能受oracle修正或fallback帮助，不能用它单独证明proxy划算。

在0.005–0.100范围，全部audit通过且无full fallback；reference recall均为98%，reference precision范围97.03%–98.99%。有时比full oracle的reference precision更高，是auto-no恰好去掉oracle的false positives，不是已证明LR优于oracle，也没有使用reference labels免除audit。

0.030的100次均为reference precision97.03%、recall98%，outputs与Full DeepSeek一致；每次保留4,296–4,318条未经oracle查询的auto-no。Threshold0.500有32/100次达到census；threshold1全部census。必须同时看cost、audit pass与fallback/census。

每个model单独取20次audit的mean，最低cost对应threshold依次为seed11:0.030、seed23:0.035、seed37:0.040、seed53:0.030、seed71:0.030。跨model平均最优不等于每个model都最优。

## 对下一步的含义

把0.030作为当前development candidate是合理的，0.020–0.030也形成接近的低成本区域。下一步应先冻结candidate与comparison规则，再在fresh query pool验证payoff；不继续根据fresh结果逐次改threshold并把它称为independent confirmation。

本轮是用户请求的post-hoc development sweep。Original primary threshold0.1、以前的0.01 /0.03记录均保留；从24个thresholds中选最便宜者没有自动获得simultaneous /post-selection95% guarantee。这个实验支持“routing与audit共同决定cost”的机制，尚未证明跨dataset、N或prevalence的break-even boundary。

## Artifacts与验证

- [Plan · plan.json](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-dbpedia-film-10k-p001-v1.zip)、[完整2,400次ledger · per-run.csv](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-dbpedia-film-10k-p001-v1.zip)、[汇总CSV · summary.csv](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-dbpedia-film-10k-p001-v1.zip)、[每个model的mean · by-model.csv](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-dbpedia-film-10k-p001-v1.zip)。
- Stage/output masks（本地底稿）、每次audit的checkpoints与bounds（本地底稿）。
- [Verification · verification.json](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-dbpedia-film-10k-p001-v1.zip)、[独立重建检查 · independent-verification.json](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-dbpedia-film-10k-p001-v1.zip)、[PDF figure · threshold-cost-sweep.pdf](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-dbpedia-film-10k-p001-v1.zip)。
- 500个与既有study重叠的replays准确复现；35个原routing artifacts保持原hash。独立重建覆盖2,400次的paid rows、stage costs、outputs、metrics与audit抽样/停止，含200次boundary controls。
- 运行入口依次为`sweep_threshold_005.py`、`verify_threshold_sweep.py`、`report_threshold_sweep.py`；均不调用付费API。
