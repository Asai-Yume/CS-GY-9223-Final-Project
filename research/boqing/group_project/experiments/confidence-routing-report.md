# 用 LR score 分配 DeepSeek 调用：成本与质量实验

日期：2026-12-08。已完成 existing-cache replay；新增 DeepSeek API calls = **0**。

追加结果：[0.03 threshold comparison](threshold-003-report.md) 已完成。相同5个models各20次audit时，0.03 mean API cost¥1.0211，低于0.01的¥1.0994和0.05的¥1.2377，仍需fresh-query确认。下面保留原study的primary与grid，不追溯改写。

最新追加：[每隔0.005的完整sweep](threshold-grid-report.md) 已完成24个thresholds /2,400次replay。0.030仍是当前grid的最低mean cost；0.025仅贵约¥0.0068/query，0.035开始出现更多80%audit。全部为同一development pool，原study记录保留。

用户后续已采用0.030为下一轮默认threshold；见[当前配置 · next-confirmation-candidate.json](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-dbpedia-film-10k-p001-v1.zip)。以下0.01候选与primary0.1均为历史阶段记录，不代表当前默认值。

**结论：score routing 在当前 development pool 上有潜力，但 threshold 与 audit cost 都很重要。预先指定的 threshold0.1，在原5次 NN runs 中没有改善此前成本；探索的 threshold0.01 则约需¥1.10 API cost，对比 Full scan 的¥1.80。后者仍是 development-selected candidate，尚未在新 query 上确认。**

## 1. 这次具体做了什么

让同一个 LR 给 remaining records 打分，按固定 threshold 分工：

- 已在 training 阶段问过 DeepSeek 的 rows，直接保留这些 paid answers。
- 未问过的 rows 中，**score >= threshold**：交给 DeepSeek 判断，yes/no 都计费。
- **score < threshold**：暂时由 LR 判 no。
- 对被暂时判 no 的区域，运行原来的 audit；不达标则继续检查或 fallback。已付费 rows 不重复计数。

最终所有 yes 都来自 DeepSeek；LR 只负责排除一部分 records。这改变了执行方式，使用的仍是原有 LR 和 training samples。Raw score 没有经过 probability calibration；0.01不能解释成已经验证的“99%正确 confidence”。

## 2. 预先固定的实验与 evidence boundary

在此次 replay 前保存 [Plan · plan.json](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-dbpedia-film-10k-p001-v1.zip)：

- **Primary policy：NN、training budget1000、threshold0.1。** 这条规则先于新结果固定；不得将之后表现更好的0.01改写成原 primary hypothesis。
- Methods：Random、NN、Query-guided；budgets200 /500 /1000；seeds11 /23 /37 /53 /71。
- Threshold grid：0、0.01、0.05、0.1、0.2、0.5、1。0是交给 oracle 处理全部 rows 的 control；1是没有 additional routing 的 control，已付费 training answers 仍保留。
- 共315个 policy cells；7个因同一个 one-class Random training run 无法训练，直接 fallback，完整保留。共44个可训练 models，与原45个对应 baseline cells（含1个 one-class）核对；没有 convergence warnings。
- 同一 frozen MiniLM、LR C=10、同一 training-row IDs。没有重挑 training examples 或根据 routing 结果重新训练。
- Main cost / quality 都来自原10k development query，100 reference films、101 DeepSeek yes。Oracle labels 来自此前真实 full scan；reference labels 只供 evaluator 使用。
- 原 five-look audit 保持不变：5% /20% /50% /80% /100%，相同 finite-population bounds、每个 two-sided interval 的 alpha=.005，原 precision / recall lower-bound targets 都为90%。没有为此策略放宽 audit。

对这个 gate，已确认的 returned positives 为 K，auto-no 区域的 oracle positives 上界为 U；非空输出的 oracle-relative precision 为1，recall lower bound 为 K/(K+U)。Audit 仍证明冻结的 pre-audit output；通过后再用 audit 已取得的 answers 修正相应 rows。不会因为 audit 找到了 positives，就无条件宣称最初的排除是可靠的。

Grid 的每个 bound 只适用于对应 fixed policy。事后从多个 thresholds 里挑最便宜者，不自动获得整体95%的 post-selection guarantee；也不能把阈值选择所需的实验视为部署时免费的工作。这里完整报告 grid，并将0.01作为下一轮需独立确认的 candidate。

## 3. 原5个 paired runs：Primary 与 sensitivity

以下均为 training budget1000。API cost 是各 policy 所需 unique rows 的历史 token-based CNY valuation，非新 invoice；local compute 尚未计价。

| Policy | Mean training rows | Mean routing rows | Mean audit rows | Mean total oracle rows | Mean API cost | 相对 Full scan savings |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full DeepSeek | — | 10,000 | — | 10,000 | ¥1.7981 | 0% |
| 原 NN proxy + audit | 1,000 | 0 | 7,200.4 | 8,200.4 | ¥1.4734 | 18.06% |
| **NN gate0.1：预设 primary** | 1,000 | 91.4 | 7,127.4 | 8,218.8 | ¥1.4764 | 17.89% |
| NN gate0.05：探索 | 1,000 | 192.2 | 4,933.0 | 6,125.2 | ¥1.1008 | 38.78% |
| **NN gate0.01：探索 candidate** | 1,000 | 1,292.0 | 3,854.4 | 6,146.4 | ¥1.0992 | 38.87% |
| Random gate0.1 | 1,000 | 251.8 | 6,474.0 | 7,725.8 | ¥1.3900 | 22.70% |
| Query-guided gate0.1 | 1,000 | 117.8 | 7,106.0 | 8,223.8 | ¥1.4772 | 17.84% |

表中有 routing 的这些 policies 均未 full fallback；final reference precision / recall 均达到90%。NN gate0.01 的5次 final reference precision 全部为97.03%、recall98.00%。其他 grid cells 的目标最终也都满足，但其中有 full fallback / census，不能只看 final quality 判定有 payoff。

Primary gate0.1 没有在这5次里降低原 NN 成本。Random 却从此前 full fallback 改善到了有 API savings，说明 classifier 的 standalone quality 排名不能直接代替完整 execution policy 的成本排名。

## 4. 一个具体 run，解释钱去了哪里

NN、seed11、training budget1000：

| Threshold | Training | 提前交给 DeepSeek 的 additional rows | Audit additional rows | Full fallback additional rows | 总 oracle rows | 最终由 LR 保留 no 的 rows | API cost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.1 | 1,000 | 99 | 7,121 | 0 | 8,220 | 1,780 | ¥1.477864 |
| 0.01 | 1,000 | 1,349 | 3,826 | 0 | 6,175 | 3,825 | ¥1.105195 |

**0.01 更谨慎地自动排除 records：它提前问 DeepSeek 的更多，但 audit 检查的反而少了。** 因而 total cost 降低。这个 run 保留3,825条未经 oracle 查询的 no；最终 labels 恰好与 Full DeepSeek 相同，是这些 auto-no 判断在本 pool 上都与 oracle 一致，不是复制全表 oracle labels 或隐含 full fallback。

5个 NN gate0.01 runs：

| Seed | Training | Routing | Audit | 最终 auto-no | 总 oracle rows | API cost |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 11 | 1,000 | 1,349 | 3,826 | 3,825 | 6,175 | ¥1.105195 |
| 23 | 1,000 | 1,301 | 3,850 | 3,849 | 6,151 | ¥1.097057 |
| 37 | 1,000 | 1,304 | 3,848 | 3,848 | 6,152 | ¥1.099802 |
| 53 | 1,000 | 1,279 | 3,861 | 3,860 | 6,140 | ¥1.099830 |
| 71 | 1,000 | 1,227 | 3,887 | 3,886 | 6,114 | ¥1.094289 |

每个 run 的 output source / charged row 已保存，包括 seed11 row-level CSV（本地底稿）。五次最终均与 full oracle labels 一致；约3,800条结果保留 auto-no，实际所需 oracle labels 只有约6,100条。这里的“所需”来自 cached replay；研究已经拥有完整 cache，不能混称为本轮新发出了6,100次请求。

## 5. 为什么又做 audit randomness 检查

原 grid 的成本随 threshold 变化并不平滑。检查发现，coarse audit checkpoints 加上少量 remaining oracle positives，会使 audit 有时在50%停、有时要到80%甚至100%。因此追加了固定的诊断：**同样5个已训练 models，每个重新抽20次 audit，完整保留全部100次；不挑最好一次，不改变 model / threshold。** 共5种 policy、500次 audit replay。

| Policy | Audit repeats | Mean API cost | 相对 Full scan savings | 在50% /80% /100%停止的次数 |
| --- | ---: | ---: | ---: | --- |
| 原 NN proxy | 100 | ¥1.6261 | 9.56% | 0 /53 /47 |
| NN gate0.1 | 100 | ¥1.3424 | 25.34% | 28 /72 /0 |
| NN gate0.05 | 100 | ¥1.2377 | 31.17% | 51 /49 /0 |
| NN gate0.01 | 100 | ¥1.0994 | 38.86% | 100 /0 /0 |
| NN gate0.2 | 100 | ¥1.3495 | 24.95% | 26 /74 /0 |

**此前18% savings 是原5个 runs 的观察结果，不是稳定的期望值。** 这次扩大 audit 随机性检查后，原 NN proxy 的平均 savings 只有9.56%。Gate0.05 的原5次约38.8%也偏乐观，在100次 audit replay 中为31.17%；gate0.01 在本诊断下约38.86%，API cost range为¥1.0904–1.1073。

这是同一 data /5个 fixed models 的 audit-cost sensitivity，不是100个独立 datasets，不是95% coverage 的经验验证，也不能证明跨数据集稳定。Original-five 和 repeated-audit 两张表分别保留，不能把一张表里较好的数与另一张表的 baseline 混用。

在当前 development pool，gate0.01 排除的区域没有 oracle positives，所以每次 audit 都在50% checkpoint 停止。Gate0.05 留下1个、gate0.1留下1–2个 oracle positives；它们在 reference labels 中却是 non-films。这说明 oracle-relative certification 与 reference quality 的区别会影响成本。没有用 evaluator 的 reference labels 去免除这些 audit 费用或改写 oracle。

[Routing cost comparison · confidence-routing-comparison.png](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-dbpedia-film-10k-p001-v1.zip)

## 6. 已有20k上的额外检查，只看 gate

复用此前已查看过的20k reference evaluation scores，检查“哪些 rows 会被丢掉、哪些会交给 LLM”。这是 exploratory diagnostic；没有对这些 routed rows 调用 DeepSeek，也没有用 reference labels 冒充 DeepSeek answers。

| NN1000 threshold | 20k中会交给 LLM 的 rows，5次范围 | 被 gate 丢掉的200条 reference films，5次范围 |
| --- | ---: | ---: |
| 0.01 | 3,442–3,659 | 0 |
| 0.05 | 848–895 | 0 |
| 0.1 | 523–538 | 0–1 |
| 0.2 | 375–391 | 2–3 |
| 0.5 | 241–248 | 14–15 |

Gate 没丢掉电影，不意味着最终 recall=100%：后续 oracle 自身仍可能判断错。这里没有20k pipeline 的 final precision / recall、audit cost 或 monetary payoff。该20k已用于此前比较，不能把此结果称为新一轮独立 confirmation。

## 7. 对项目的影响与下一步

本轮收益来自**让 LR 排除一部分 records、让 DeepSeek 确认其余 records，以及由此改变 audit 工作量**。它没有使 standalone LR 的原 precision 突然变高，也不构成新的 foundation model / 独创 learning algorithm。

此阶段建议的 **NN + LR C10 + training1000 + gate0.01 + 原 audit** 已保留于[历史candidate configuration · gate-001-before-user-selection.json](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-dbpedia-film-10k-p001-v1.zip)。后续step0.005 sweep与用户选择已将当前默认更新为0.030，在新query pool与Full scan、原proxy、Random gate等做相同quality要求下的cost comparison。新pool排除旧10k、smoke、已查看20k的重复records；不得在confirmation上再调threshold。

API margin 约¥0.70/query，仍需支付原10k embedding（此前11.01秒）、sampler / training / routing / audit 的 local compute。当前没有 local人民币估值，不能写成 end-to-end monetary savings；replay timing 也不是实际 API latency。Pricing 沿用此前 response usage / historical China-region rates，不是重新报价；失败请求 billing 的旧限制仍保留。

原 audit 偏保守，影响成本结论的范围是这套 protocol。未来若改 audit schedule / bounds，应与 routing 变化分开对照。Jev 后续接入时，也应考虑给它相应的 score-routing policy，避免只优化 LR 一侧的执行方式。

## 8. 文件与验证

- [315次完整结果 CSV · per-run.csv](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-dbpedia-film-10k-p001-v1.zip)：training / routing / audit / fallback 的 count 和 CNY cost，pre / final quality，是否保留 auto-no。
- [按 method / budget / threshold 汇总 · summary.csv](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-dbpedia-film-10k-p001-v1.zip)。
- [500次 audit-randomness runs · audit-randomness-runs.csv](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-dbpedia-film-10k-p001-v1.zip) 与 [汇总 · audit-randomness-summary.json](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-dbpedia-film-10k-p001-v1.zip)。
- [20k gate-only diagnostic · reused-20k-gate-only.csv](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-dbpedia-film-10k-p001-v1.zip)。
- [Verification · verification.json](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-dbpedia-film-10k-p001-v1.zip)：315个 policies 的 gate masks、独立stage counts / costs、output provenance 和 metrics 重建；88个 boundary-control checks；10,201个既有 artifacts hashes 未变。
- [Candidate row-output verification · candidate-output-verification.json](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-dbpedia-film-10k-p001-v1.zip)。原始 score / training IDs、所有 paid / output masks、source hashes 均保留。

运行：`confidence_routing.py` → `verify_confidence_routing.py` → `plot_confidence_routing.py`。全程本地读取既有 cache；没有 credential、external labeling 或新付费调用。
