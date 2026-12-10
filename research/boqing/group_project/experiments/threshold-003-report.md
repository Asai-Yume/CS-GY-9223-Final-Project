# 0.03 score threshold：追加 comparison

日期：2026-12-08。用户在看到0.01 /0.05结果后提出测试0.03；本轮是追加 development analysis，新增 API calls=0、新增 model fits=0。

后续已完成[每隔0.005的threshold sweep](threshold-grid-report.md)：24个thresholds、2,400次replay。0.030仍是当前grid的最低mean API cost；本文件保留此前三点comparison。

**当前10k DBpedia film pool 上，0.03比0.01和0.05的平均 API cost 更低。** 同5个 frozen NN1000 /LR C10 models，每个使用原先相同的20个 audit seeds。每种 threshold 共100次 audit replay；这是固定数据上的 audit randomness，不是100个独立 datasets。

| Threshold | Mean training rows | Mean routing rows | Mean audit rows | Mean total DeepSeek rows | Mean API cost | 相对 Full scan savings |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full scan | — | 10,000 | — | 10,000 | ¥1.798081 | 0% |
| 0.01 | 1,000 | 1,292.0 | 3,854.4 | 6,146.4 | ¥1.099362 | 38.86% |
| **0.03** | **1,000** | **384.4** | **4,308.0** | **5,692.4** | **¥1.021089** | **43.21%** |
| 0.05 | 1,000 | 192.2 | 5,698.91 | 6,891.11 | ¥1.237703 | 31.17% |

三者均无 full fallback；training / routing / audit 没有重复计费。Cost 复用已有 response token usage 与历史 CNY pricing，是每种 policy 所需 API usage 的估值，并非本轮真实新增支出。Local compute 尚未计价，因此 savings 是 API-only。

## 为什么0.03更省

规则仍是：paid training answers保留；未知 row 的 score < threshold 时先判 no，否则交给 DeepSeek；最后 audit 自动判 no 的区域。Threshold 是未 calibration 的 LR score cutoff，不是 statistical confidence。

从0.01升到0.03，平均提前交给 DeepSeek 的 rows 少907.6条；需要 audit 的 rows 多453.6条，合计仍少454条。两个 threshold 在这5个 models 上排除的区域都没有 DeepSeek positives，因此100次 audit 均在50% checkpoint通过。0.03每次保留4,296–4,318条无需 oracle 查询的 auto-no。

0.05提前问得更少，但排除区还有1个 DeepSeek positive，100次中49次 audit 要推进到80% checkpoint。这里该 row 的 reference label 为 non-film，仍不能用 reference label 代替 oracle 或免除 audit cost。

0.03的100次 final reference precision 均为97.03%、recall均为98%；最终 outputs 与 Full DeepSeek 一致。相同结果来自已查询 rows 的 oracle answers加上正确保留的 auto-no，**不是 full fallback，也不是 standalone LR 达到了这个 quality**。API cost range 为¥1.015991–1.027182。

## 原5次与已有20k diagnostic

原5个 audit draws另行保存：0.01 mean¥1.099235、0.03 mean¥1.020195、0.05 mean¥1.100805。主要比较使用上表各100次 audit，不混用原5次较有利的结果。

复用已有20k scores时，0.03会把1,283–1,372条交给 DeepSeek，200条 reference films中未被 gate 丢掉的为200条，5个 models都如此。这里没有实际 DeepSeek answers / audit，不能称为新的 pipeline quality 或 payoff confirmation；该20k此前已用于 evaluation。

## 下一步与验证

0.03可加入下一轮 fresh-query comparison，与0.01、0.05一起在看新结果之前冻结。当前结果不证明0.03是 universal optimum；本轮没有启动新 paid scan，也没有将事后选择改写成原 study 的 primary hypothesis。主问题仍是满足相同 quality targets 后的 total cost payoff，不能把项目变成只寻找某个 dataset 上最好的 threshold。

运行入口：`compare_threshold_003.py`。它只读取固定 scores / training IDs / oracle cache，调用原 audit，保留原 bounds与checkpoints。全部315次 replay中，105次是新增0.03结果，210次准确复现此前0.01 /0.05原5次与repeated-audit结果；原27个 routing artifacts未修改。

- [预先保存的追加 plan · plan.json](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-dbpedia-film-10k-p001-v1.zip)
- [逐次 ledger · per-run.csv](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-dbpedia-film-10k-p001-v1.zip)与[summary · summary.csv](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-dbpedia-film-10k-p001-v1.zip)
- 保存的 stage / output masks（本地底稿）
- [Verification · verification.json](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-dbpedia-film-10k-p001-v1.zip)与[独立重建检查 · independent-verification.json](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-dbpedia-film-10k-p001-v1.zip)

独立重建检查覆盖315次的 routing masks、stage counts、cost sums和final metrics；新增0.03的105次均确认无 full fallback、保留至少4,296个 auto-no，且最终 output与full oracle一致。
