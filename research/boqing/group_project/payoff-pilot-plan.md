# Cost-payoff pilot plan

2026-12-09最新执行状态：新增plant4组与Toxic Conversations6组的真实Full scan /Random /NN比较已完成并核验，见[跨dataset结果](cross-dataset-results.md)。新tasks沿用budget1,000、gate0.030与原audit；保留独立standalone LR evaluation。当前已有两种dataset families，Jigsaw /Jev仍待对齐；以下日期较早的状态段落作为历史记录，不覆盖最新结果。

2026-12-08当前固定candidate：NN discovery + frozen MiniLM + balanced LR C10 + training1000 + routing threshold0.030 + 原audit。现已完成[0.1% comparison](experiments/rarity-query-report.md)：10k /50k的Random和NN全部census，无API savings，reference precision亦未达标。此前1%下NN50k savings73.05%仍是该setting的结果。参数未因negative result修改；详细protocol见Section18，完整multi-dataset study未完成。

日期：2026-12-07。状态：用户已选择 DeepSeek non-thinking 作为真实 LLM oracle；[100-row engineering smoke](experiments/smoke-report.md) 已运行，[10k Full scan + Random LR / audit pilot](experiments/pilot-10k-report.md) 也已运行；完整 multi-setting study 尚未完成。Smoke 的 10% prevalence 不替代下述 10k / 1% pool。

整体 research story、original proposal hypotheses 与 experiments / evidence / final deliverables 的对应关系，统一见 [Project sync](project-sync.md)。本文件负责 implementation protocol；一个 10k smoke run 是第一步，不是整个 project 的完成标准。

本文件更新实验主线，替代旧的独立 candidate-screening 顺序。三个核心 datasets 改为 DBpedia-14、Toxic Conversations、Jigsaw；Jev baseline 接入 teammate 的结果。

## 0. 实验在做什么：简明版

我们比较的是：在 precision / recall 达标的前提下，先训练一个便宜的 proxy、再 audit，是否比直接调用 DeepSeek 处理全表更省钱。

第一个具体任务是 DBpedia film：构造 10,000 条 descriptions、其中 1% 即 100 条属于 film 的 query pool，执行 predicate “Is this entity a film?”。Reference labels 供 benchmark builder / evaluator 使用，执行策略只能通过 oracle interface 获得付费 labels。

1. **Full DeepSeek scan：**每条 row 都调用 DeepSeek non-thinking，得到直接执行的 quality、token cost 与 latency。
2. **Random LR proxy：**抽一小部分 rows 请 DeepSeek label，用相同 frozen embeddings + LR 学习该 predicate，处理其余 rows；再用独立 DeepSeek audit 检查是否满足 targets。未通过就 fallback，所有已经花掉的 cost 都保留。
3. **Discovery LR proxy：**后续只更换 training rows 的选择方式，尽量发现更多 positives；检验它是否降低完整 total cost。
4. **Jev：**接入 teammate 的现成 decision-model baseline，在同一 pool / quality requirements 下比较 cost。

首个 deliverable 是 Full DeepSeek vs Random LR 的完整 comparison table。先完成这个小任务，再改变 dataset size / positive prevalence、加入 discovery candidates 和其他 datasets，最后得到 break-even map。短 gold-oracle smoke 用于检查 pipeline，真正 monetary payoff 的结论由真实 DeepSeek usage 支持。

## 1. 核心问题与成功标准

> When does a query-specific proxy pay off for rare-event semantic filtering, after accounting for discovery, certification, and fallback, compared with full LLM scanning and a Jev-based baseline under the same precision and recall requirements?

主要改变两个因素：dataset size N 和 positive prevalence p。Discovery strategy 是实验中的一个变量，最终指标是 quality-constrained end-to-end cost。

Pilot defaults：precision target = 0.90、recall target = 0.90、audit failure probability delta = 0.05。这些是预先选定的起点，不是最优设置；正式 evaluation 前冻结。每个方法都报告实际 quality，未达到 targets 的 run 记为 infeasible，不以低 cost 计作 winner。

第一轮需要回答：

1. Random-sample proxy 在哪些 settings 有 savings，哪些 settings 因 audit / fallback 失去 savings？
2. 更换 discovery strategy 后，total cost 是否下降，break-even boundary 是否移动？
3. 如果直接使用 Jev 已足够便宜且达标，query-specific training 是否仍有价值？

## 2. Baselines 与 candidates

| ID | Strategy | 第一轮角色 |
| --- | --- | --- |
| B0 | Full oracle scan；真实 LLM 阶段使用 Full LLM scan | 全表 reference cost；human-gold quality 单独检查 |
| B1 | Jev-only | Teammate 提供 fixed-version scores / predictions 和 cost；先获得 quality profile |
| B1a | Jev + independent audit / fallback | 将 Jev 放入共同的 quality-control pipeline，计入 Jev 全表 inference、audit 和 fallback costs |
| B2 | Uniform random sampling + LR proxy + audit / fallback | 最基本的 proxy baseline，必须保留 |
| C1 | Cluster-bandit sampling + 同一 LR / audit / fallback | 检验 improved discovery 是否改变 total cost |
| C2 | Nearest-neighbor expansion + 同一 LR / audit / fallback | 检验 local expansion 的 savings 与 failure modes |

Jev 是预训练 decision model baseline，不是 discovery sampler。B1 与 B1a 分别报告；Jev-only 未达标时，不能直接与达标 pipeline 宣称等价 savings。Jev 和 LLM 的一次 row evaluation 价格不同，不用 raw call count 直接比较二者的 monetary cost。

本阶段不新增第四种 sampler。TAR 和更复杂的 BARGAIN comparison 留在后续 scope review；若最终不实现，需要同步收窄原 proposal 的相应承诺。

## 3. 第一轮数据与 experiment matrix

数据源：

- [DBpedia-14](https://huggingface.co/datasets/fancyzhx/dbpedia_14)：使用 ontology-derived benchmark labels，不笼统称为逐条人工 annotation。
- [Toxic Conversations](https://huggingface.co/datasets/mteb/toxic_conversations_50k)：使用 toxic / not-toxic reference labels。
- [Jigsaw Toxic Comment Classification](https://www.tensorflow.org/datasets/catalog/wikipedia_toxicity_subtypes)：使用英文 Wikipedia comments 和 human reference labels，记录下载版本与 schema mapping。

| Dataset | Pilot predicates | N | Prevalence | Settings 数量 |
| --- | --- | --- | --- | --- |
| DBpedia-14 | film、plant | 10k、50k | 1%、0.1% | 2 × 2 × 2 = 8 |
| Toxic Conversations | toxic | 10k、50k | 保持自然分布，记录实际比例 | 2 |
| Jigsaw | threat | 10k、50k | 保持自然分布，记录实际比例 | 2 |

第一轮总计 3 datasets、4 predicates、12 settings。先使用定义最清楚的 filters。DBpedia 的 person / organization / place / organism，以及 Jigsaw identity_hate / severe_toxic，进入下一轮扩展；开始前明确 prompt 与 label mapping。

**Pool construction：**

- 用发布的 train split 构造 development query pools，固定 dataset seed；所有 methods / sampler seeds 共用同一 setting 的 pool。
- DBpedia 按 fixed predicate 分别抽取 positives / negatives，固定 negative-class mixture，构造给定 N、p；全部 without replacement。若 available counts 不足，缩小预先定义的 grid 并记录原因，不复制 rows 凑数。
- Toxic Conversations / Jigsaw 采用固定的 uniform subsets，不根据看到的 positive counts 反复挑 subset。清理重复 rows 后若不足 50k，使用清理后的实际 N 并记录。
- 检查 cross-split text duplication；记录每个 pool 的 row IDs、content hashes、N、positive count、prevalence、predicate definition。
- N=10k、p=0.1% 只有 10 个 positives，作为 finite-pool stress case 报告原始 counts，不据此宣称稳定的跨数据泛化结果。
- Gold labels 保留在 benchmark builder / evaluator 一侧。Sampler 只看到 rows、embeddings、已请求的 oracle labels。

**Evaluation population：** 本研究执行的是当前 query pool 上的 filter。主要 quality 对整个固定 pool 的最终输出计算，不能只评估被 sampler 选中的 rows，也不比较每个方法各自不同的 remaining subset。已付费获取的 training labels 可用于这些 rows 的输出，剩余 rows 使用 proxy；这属于 online query execution，不作为 unseen-example classification 的证明。

官方 test split 保留为后续未参与 policy selection 的 confirmation pool。配置冻结后，在 confirmation pool 上仍按相同 query protocol 获取有预算的 oracle labels；human gold 继续只给 evaluator。模型 / prompt / thresholds 不能通过查看 final gold 调整。

## 4. 共同 pipeline 与 sampler defaults

Pipeline：initial sample → discovery / training → frozen output → independent audit → accept 或 fallback → full cost / quality evaluation。

| 项目 | Pilot default |
| --- | --- |
| Embeddings | 一个 frozen sentence embedding model；所有方法共享 vectors；implementation kickoff 时固定 model ID / revision、normalization、truncation policy |
| LR proxy | Class-weighted logistic regression，L2、C=1、class_weight=balanced；所有方法同配置 |
| Initial sample | 100 个 uniform rows；同 setting / seed 下三个 samplers 完全相同；计入总 budget |
| Training budgets | 累计 200、500、1,000 labels |
| Batch size | 10；batch labels 返回后统一更新 sampler |
| Sampler seeds | 11、23、37、53、71，paired comparison |
| Decision threshold | LR 第一轮固定为 0.5；Jev 记录 teammate 预先固定的 threshold；都必须在 audit 前冻结 |
| Adaptive exploration | Cluster-bandit 与 nearest-neighbor 都保留 20% global uniform exploration |

- **Random：**remaining pool 中 uniform sampling without replacement。
- **Cluster-bandit：**normalized embeddings 上 K-means，K=50；每 cluster 使用 Beta(1,1) prior，以已获得的 positive / negative oracle labels 更新 success / failure counts。每轮 2 个 global-uniform rows，8 个由 Thompson sampling 选择 cluster 后在 cluster 内 uniform 抽取。Initial / exploration labels 也更新 posterior。
- **Nearest-neighbor：**score 为与已发现 oracle-positive anchors 的 maximum cosine similarity。每轮 2 个 global-uniform rows，8 个最高 similarity remaining rows；无 positive anchor 时整轮 uniform。采用 exact similarity 的 incremental updates，记录其 compute overhead。

这两种 adaptive methods 是明确的 simplified adaptations，不声称完整复现 LTS / SEALS / AnchorAL。Positive yield 的优势需要由实际 cost / quality 结果支持。

若 labels 只有一个 class，记录 proxy 尚不可训练，并直接 fallback；保留这些 runs。不存在免费 positive seeds。固定 0.5 是 diagnostic policy，不代表所有可能 threshold 下的最优 proxy；结果不足时，在 development 阶段加入统一、计费的 threshold-selection protocol，再冻结后评估。

每个 sampler 跑一条到 training budget 1,000 的 trajectory；200 / 500 / 1,000 是三个独立的 hypothetical query-policy checkpoints。各 checkpoint 的 audit 使用独立 ledger，不能把较早 checkpoint 的 audit labels 泄漏给后续 discovery trajectory。比较不同 training budgets 时，不从同一个 query 的多个 audit 结果中临时挑最便宜的 accepted policy。

## 5. 最小可执行 audit / fallback

所有 proxy candidates 与 Jev 使用共同的 audit 原则：freeze model、prompt、decision threshold 和 candidate output 后再抽样。

1. 已获取的 training oracle labels 作为已知部分；其余 rows 按 frozen predicted-positive / predicted-negative 分成两个 strata。两个 strata 都有 sampling opportunity。
2. 每个 stratum 生成独立的 uniform random permutation。固定 audit checkpoints 为该 stratum 大小的 5%、20%、50%、80%、100%，取整向上；小 strata 可以直接 census。记录每个 stratum 的实际 sample size。
3. 用 without-replacement sampling 的 finite-population hypergeometric confidence intervals 估计两个 strata 中 positive counts。必须处理 zero observed positives；不能用“0 次 error”当作真实 error rate 为 0。
4. 整个 audit 最多 5 次 looks、2 个 strata。将 delta=0.05 预分配给 10 个 intervals，每个 interval failure probability 为 0.005，形成 simultaneous bounds；census 时 counts 是精确值。不能把五次普通 95% intervals 当作一个 95% sequential guarantee。
5. 用 simultaneous count bounds 得到 precision / recall lower bounds；两者都达标才接受。没有 predicted positives 或无法得到有效 bound 时不接受。
6. 所有 checkpoints 都未通过时 fallback 到 oracle，复用已有 labels，只处理 remaining rows。Full census 后已有全表 oracle labels，fallback 不产生第二次全表调用。

参考定义：training 中已知 oracle positives 数量为 K，unlabeled predicted-positive stratum 大小为 n_plus，其 positive-count lower bound 为 L_plus，predicted-negative stratum 的 positive-count upper bound 为 U_minus。Candidate output 包含 training positives 和全部 predicted-positive rows，则可用：

`precision_lower = (K + L_plus) / (K + n_plus)`

`recall_lower = (K + L_plus) / (K + L_plus + U_minus)`

处理 denominator=0；此时不声称满足 positive-retrieval targets。Jev 没有 query-specific training 时 K=0。第一版审计上述 frozen output；通过后可用已审计的 oracle labels 纠正对应 rows，这不会降低 oracle-relative precision / recall。对 human gold 的影响仍单独测量。

上述 audit 是保守的共同 baseline，不宣称 optimal sample complexity。Pilot 要检查其 coverage、acceptance / fallback 行为与 cost；若过于保守，结果写明该 protocol 的适用范围，再用 development experiments 比较更有效的 audit。

**重要区分：**LLM labels 驱动的 audit 只提供 oracle-relative certification。最终 human-gold precision / recall 单独报告；不能由 oracle-relative pass 推断 human-gold targets 必然满足。Full LLM scan 若自身不满足 human targets，也标为 infeasible。

## 6. Cost ledger 与两阶段执行

每个 query-policy run 都记录：embedding、clustering / similarity preparation、training-label acquisition、sampler selection、proxy fitting / inference、audit、Jev inference，以及 fallback。报告 cold-start 和已有 embeddings 可复用的 warm-start 两种假设；两者分开，不把缓存视为无条件免费。

用户指定 DeepSeek 的 primary monetary ledger 使用官方中国区 **CNY** list prices，按 peak / off-peak usage 分别计算，不从 USD 汇率换算；具体费率与当前 10k working budget 见 [CNY budget](full-scan-cost-estimate.md#0-当前执行口径cny-与-10k-pilot)。原 smoke 的 USD summaries 是历史 artifacts，CNY 通过保存的 token usage 重新 valuation，不重复调用 oracle。其他 provider 若只有 USD billing，保留原币种并显式记录 comparison 的 conversion assumption。

同一 run 内，重复使用相同 row / predicate / oracle label 不重复收费：

`unique_oracle_labels = |training_rows UNION audit_rows UNION verification_rows UNION fallback_rows|`

Full fallback 的 oracle-label count 通常回到 N，另有已发生的 local overhead。不能错误写成 training + audit + N 而忽略 reuse。实际 retries / failed billed requests 另外记账。

区分 logical row evaluations、HTTP requests、input / output tokens 和 billed dollars。Global research cache 的命中可降低实际研究开销，但每个 strategy 仍承担独立部署时应有的 logical query cost。

**Stage A：gold-oracle replay，用于 pipeline checks 与后续 label-noise diagnostic。**

- 请求 label 时才返回 human / benchmark reference label；这是相对于 reference 的 perfect-oracle assumption。
- B0 名称为 Full gold-oracle scan，不冒充真实 Full LLM scan。
- 主 cost 指标先报告 `unique_oracle_labels / N`、training / audit / fallback breakdown 和 measured local runtime。
- 没有真实 oracle prices / token usage 时，dollar cost 记为 not measured。若做 monetary sensitivity analysis，显式列 unit-price / compute-cost assumptions；不把未估值的 local compute 当成零。
- Jev 已有 compatible row-level output 时，可做其真实 scores + gold-oracle fallback 的 hybrid diagnostic，但明确标注该条件；缺少数据时该项记 pending，不阻塞其余 replay。
- 先完成一个 setting 的短 smoke，再进入该 setting 的真实 DeepSeek comparison；不要求先跑完全部 gold-replay grid。若后续要隔离 oracle-label noise，再追加 matched gold-replay experiments。

**Stage B：固定真实 LLM oracle，确认实际 payoff。**

- 2026-12-07 用户选择 **DeepSeek V4.1 Flash、non-thinking**。使用官方 `deepseek-flash` API，显式设置 `thinking.type=disabled`，仅输出 yes/no。该 API alias 当前官方文档对应 DeepSeek-V4.1-Flash-1017；记录实际响应 model ID、运行日期、已知 backend version、prompt / tokenizer-relevant preprocessing / decoding config hashes，不假设 alias 永久不变。
- Full LLM scan、LR training labels、independent audit、fallback 全部使用同一 DeepSeek oracle configuration；reference labels 独立用于评价 DeepSeek 与各策略的最终 quality。Jev 仍由 teammate 提供，Qwen 保持 deferred。
- 固定 model/version、predicate prompt 和 decoding configuration，先做小样本 token / latency / dollar estimate，形成明确 batch budget 后再运行完整 grid。
- 重新运行由 LLM labels 驱动的 adaptive trajectories；不能只给 gold-replay trajectory 换 labels。
- 汇总真实 token-based dollar costs 和 measured latency；cache replay latency 与 live API latency 分开。
- 比较 Full LLM、Jev-only、Jev + audit/fallback、Random proxy、Discovery proxies；主比较只在满足预先固定 quality requirements 的 configurations 中进行。

Stage A 可以解释 oracle-label savings 和 certification overhead，真实 LLM / Jev monetary payoff 的最终结论由 Stage B 支持。

## 7. Teammate 的 Jev 接口

具体执行步骤见 [Project sync：Jev 实验指南](project-sync.md#8-jev-实验指南teammate-的具体任务)。第一轮使用官方 Noul primitive，保存返回的 `noul` 为 `p_yes`；Noul 无独立 confidence field。Teammate 先交 Jev-only row-level artifacts，audit / fallback 由主 pipeline 统一接入。

先对齐 dataset version、pool row IDs、predicate definitions 和 splits。需要 row-level artifact，至少含：

`row_id, content_hash, predicate_id, score, predicted_label, threshold, model_version, prompt_hash, input_tokens, output_tokens, latency_ms`

若一个 request 覆盖多 rows / predicates，保留 request-level usage，再按预先定义的规则分配 cost，避免同一 request 重复收费。Pin versioned model ID，记录运行日期与当时 [TypeSafe pricing](https://docs.typesafe.ai/models)。

截图式的 recall / FPR / projected precision 表作为 quality profile 保留。若没有全 query pool 的 scores，不能假定已经完成 Jev full-scan baseline；按 prevalence 推算的 precision 必须标为 projected，而非该 pool 上的 observed result。

## 8. 执行顺序、结果与下一步决策

| 顺序 | 工作 | 完成标准 |
| --- | --- | --- |
| 1 | Data / predicate manifest、gold visibility、embedding configuration、oracle / cost ledger | 所有 methods 对齐同一 pool；cost 可追溯到 rows / tokens / compute |
| 2 | 一个 DBpedia film setting：短 gold smoke 后，完成 Full DeepSeek + Random proxy + audit / fallback | 得到第一张真实 quality / cost table，覆盖 accept 和 fallback 路径的检查 |
| 3 | 扩到全部 12 settings，先完成 Full DeepSeek / Random baseline；同步对齐 Jev row-level artifacts | 找到初步的有 savings / 无 savings / quality 不达标区域 |
| 4 | 加入 Cluster-bandit / Nearest-neighbor、Jev comparison，做完整 audit / fallback cost breakdown | 判断 discovery 是否移动 payoff boundary，并解释 savings 来源 |
| 5 | 冻结 protocol，运行预留 confirmation pools，整理 final figures / report / presentation | Claims 与 evidence 对应，按相同 reference-label quality 标准比较 |

完整真实 DeepSeek grid：12 settings × 3 samplers × 5 seeds = 180 training trajectories；每条 3 个 training-budget checkpoints，共 540 query-policy records。先完成 Step 2 再扩展。若后续追加完整 matched gold-replay grid，会再产生 180 trajectories / 540 records，但不是开始真实实验的前置要求。Jev 与 Full scan 另外记录，不算入 sampler trajectories。所有 replay 共享 oracle cache；trajectory 数量不等于重复 full scans 的 API 支出。

第一轮交付：

1. **Comparison table：**dataset / predicate / N / p / method / budget / seed、human precision / recall、audit pass、fallback、training / audit / fallback label counts、local runtime；真实 API costs 可用后补齐。
2. **Cost breakdown：**检查 certification 或 fallback 是否抵消 training-label savings；local compute 与 oracle-label units 不混加。
3. **Break-even plots：**Stage A 显示 oracle-label ratio vs N / p，分开标注 local overhead；Stage B 显示 dollar-cost ratio vs N / p，并标出 quality-infeasible points。
4. **Candidate recommendation：**说明哪个方法在哪些 settings 更有价值，保留完整 baseline / failure runs。没有 universal winner 也是有效结果。

Pilot 不通过 gold/test 调参后再报告同一数据为 final evaluation；不因某个方法在少数 seeds 中表现差而删除 runs。最终选择比较相同 quality targets 下的 total cost，而非只比较 positives per label、F1 或 inference throughput。

原 proposal 后续需同步：H2 从 training-label savings 推进到 total-cost payoff；H3 分开检验 certification dominance 与 net savings；dataset / TAR / nuanced-predicate 承诺与实际完成的 scope 一致。本文件不修改已提交的 PDF 或 Overleaf。

Original H1 的 subtype / separability / failure-prediction claims、H2 的 high-prevalence trend、TAR comparison 与 reproduction claims 当前未被 12-setting pilot 完整覆盖；对应 evidence requirements 和 final-report scope 见 [Project sync Section 4](project-sync.md#4-original-proposal-hypotheses-如何对应)。

## 9. Scope revision: Qwen deferred

2026-12-06 更新：用户指出 Qwen + query-specific QLoRA 与现有 proxy training 重叠。第一轮移除整个 Qwen workstream 的必做任务，取消此前的 Base / LoRA / QLoRA training 和额外 calibration-fitting 计划。

主比较保持四类：Full LLM scan、teammate 的 Jev、Random-sample LR proxy、Discovery-oriented LR proxy。核心判断仍是相同 quality targets 下的完整 cost payoff。

- Query-specific QLoRA 可以作为更高 capacity 的 trainable proxy，但需要额外 training / tuning / evaluation，当前不单独研究。
- Frozen Qwen 只保留为后续可选的 local / open-weight comparator；它与 Jev 属于同一类现成 decision-model baseline，不另设 research question 或 milestone。
- 只有主 payoff pilot 已完成，并且需要检验结论是否依赖 Jev 时，才考虑加入 frozen post-trained Qwen3.5-4B。可选实现仅做固定 prompt 的 yes/no scoring、quality / calibration diagnostics 与同一 audit / fallback；不训练 weights，不默认 fit calibrator。
- Windows hardware 信息保留：RTX 5070 Ti 16GB VRAM、32GB RAM。[Windows context bundle](windows-qwen-handoff/HANDOFF.md) 已明确标为 deferred；旧版交接包中要求立即执行 QLoRA 的指令不再有效。
- 当前不下载或训练 Qwen，也不把它计入 180 sampler trajectories / 540 query-policy records。原有 12 settings 和主 pilot 执行顺序保持不变。

## 10. 2026-12-08 development update

[LR / NN diagnostics](experiments/lr-diagnosis-report.md) 已完成，未增加 API calls。原 C=1 results 保留；下一轮 confirmation 的 development-selected candidate 为 NN discovery + C=10 LR，threshold=.5、training budget1000，Random comparator 同样用 C=10。其余 data / oracle / audit targets 不变。当前 pool 上 NN+C10 的 API-only savings 为18.06%，尚未证明跨 pool 或 end-to-end monetary payoff；以 [confirmation config · proposed-confirmation-config.json](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-dbpedia-film-10k-p001-v1.zip) 为下轮候选配置。

## 11. 2026-12-08 curation / algorithm comparison

已完成 [AI curation 与自动 selection study](experiments/curation-study-report.md)。固定 C=10 / threshold=.5，对比 Random、NN、cluster-bandit、query-guided、AI100+Random、AI100+NN，budgets100/200/500/1000、5 seeds；新增 API calls=0。新的20k official-test pool 只做 standalone LR reference evaluation，不做 oracle / audit，不与旧10k cost ledger 混合。

结果显示 selection 改善 recall，但 budget1000 的所有 methods 在新20k上仍未同时达到90% precision / recall。原10k query 上，NN / query-guided / AI100+NN 有约18% API-only savings，其他三种没有；AI curation 与 local compute unpriced。120个 policy cells 和6个 one-class cases 全部保留。

后续优先固定 NN 与 query-guided 做新 query 的 cost confirmation，再扩 N / prevalence / datasets。AI curation / cluster-bandit 作为机制对照保留；不因 positive yield 高就升级为主要方案。当前20k已用于这轮比较，后续方法若据此调整，须用新的 evaluation data；其质量结果不是新 query payoff 的独立确认。

## 12. 2026-12-08 score-routing development update

用户同意加入基于 LR score 的分工：自动排除 low-score rows，其余交给 DeepSeek，再用原 audit 检查排除区。已完成 [Score-routing study](experiments/confidence-routing-report.md)，315个 policies +500次 audit-randomness sensitivity，新增 API calls=0；没有拟合 probability calibration。

预设 primary 为 NN1000 /threshold0.1，在原5次中没有成本改善。探索的 NN1000 /threshold0.01 在原5次与额外100次 audit draws中均约¥1.10，相对 Full scan¥1.80少约38.9%；这是当时的development-selected candidate。此阶段配置见 [已归档gate0.01 config · gate-001-before-user-selection.json](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-dbpedia-film-10k-p001-v1.zip)，相对Section10增加明确的routing阶段；当前默认已更新为0.030，原proxy结果保留为comparator。

计费 stages 改为 `training + routing + audit + remaining fallback`，unique rows不得重复收费。所有 returned yes来自oracle，low-score区仍做原audit；不降低quality targets，不使用reference labels免除认证费用。按多个thresholds挑最便宜策略不自动拥有post-selection95%保证，须在fresh pool确认并计入selection / local overhead。

已有原proxy18% savings对audit抽样敏感，同5models各20draws时约9.56%；grid与sensitivity分别保留，不能跨表挑数字比较。已查看的20k只做gate-only diagnostic，没有新的oracle / final-cost evidence。最终比较Jev时也应考虑对称的score-routing execution policy。

## 13. 2026-12-08 threshold0.03追加检查

用户提出的0.03已用相同fixed models /audit seeds完成cache replay，见 [追加报告](experiments/threshold-003-report.md)。每种threshold各100次audit：0.01 mean¥1.099362，0.03 ¥1.021089，0.05 ¥1.237703；0.03对应43.21% API-only savings，final reference precision97.03% /recall98%，无full fallback。新增API calls /model fits均为0。

下一轮可将0.03与原0.01、0.05一并列入预先固定的fresh-query comparison；当前只增加development evidence，未改写原primary threshold、未启动paid scan、未冻结新的confirmation plan。选择threshold的费用与local compute仍需纳入最终payoff判断。

## 14. 2026-12-08 step0.005 sweep

已按用户要求完成[24个thresholds的comparison](experiments/threshold-grid-report.md)：0–0.1每隔0.005，加0.2 /0.5 /1 controls；同5个NN1000 models，各20次audit，共2,400次。无新API calls /model fits，原protocol不变。

0.030是当前grid平均API cost最低点（¥1.021089 /43.21% API-only savings），0.025仅贵约¥0.0068/query；0.035有29/100次audit扩大到80%，mean cost升至¥1.150878。不同model的最佳threshold不完全一致。保留0.030为development candidate，并将0.020–0.030视为值得fresh confirmation的邻近范围，不继续把单pool上的微调当独立research contribution。

下一步仍须先冻结fresh-query comparison /selection规则，再处理新data；本轮没有创建新的confirmation plan或付费scan。Main primary0.1及所有历史results保持原样，threshold sweep不自动获得post-selection95% guarantee。

## 15. 用户已采用的下一轮candidate

用户已决定使用当前表现最好的candidate：NN1000 /C10 /gate0.030。依据24-point sweep中满足相同quality targets后的最低mean API cost，固定一个threshold用于后续fresh data，不按每个model的最好结果分别选择。Audit、quality targets与unique-row cost accounting不变，Jev不套用LR的数值threshold。

Candidate配置已固定；下一轮执行前仍须记录fresh pool manifest、comparators与当前oracle/pricing，保留完整cost ledger。这次没有发起新scan，不能把采用candidate写成fresh confirmation完成。完整threshold表格与figure保留，作为报告中的development sensitivity evidence。

## 16. 已完成第一个fresh-query confirmation

[Fresh-query report](experiments/fresh-query-report.md)记录新10k /100 reference films /1% pool。此前30,100条records按row ID /normalized text /title排除；threshold0.030、C10、training1000、samplers与audit均在scan前固定。真实full scan成功10k responses，successful API usage valuation¥1.794699；7次失败请求billing单列unknown。

Main comparison为Full scan、Random/direct、Random/gate0.030、NN/direct、NN/gate0.030；共10个新LR fits、420次cache replay，其中400次为预设primary repeated-audit summary。NN gate mean¥1.019001（43.22% API-only savings），final reference P98.04% /R100%，100/100 audit pass且无full fallback。Random gate mean¥1.297798（27.69%）；NN direct仅3.43%；Random direct无savings。

这一轮fixed-policy fresh-data replication已完成，无threshold retuning。Local compute记录了timing，仍未赋monetary rate；更大N、不同prevalence、其他datasets与Jev继续pending。该fresh pool现已使用，后续独立confirmation要继续排除其重复records；原结果与frozen plan不可覆盖。

## 17. 已完成：prespecified10k/50k scale comparison

- Protocol在新oracle结果之前冻结：DBpedia film /1%、training1000、initial100、batch10、20% random exploration、frozen MiniLM、balanced LR C10；Random与NN均比较direct score0.5和routing gate0.030，接原audit。
- 新50k train-source pool排除先前40,100条used records；预设nested10k control对齐source split与negative-class mixture。Control不是independent replication。Reference labels只用于pool construction /evaluation，sampler只看已查询oracle labels。
- 每个size重训10个LR models；5 seeds ×21 audit draws ×4 policies=420 runs，其中20 draws/model的100 runs/policy为primary，original-five单列；两sizes共840 runs。没有新threshold sweep。
- 新增真实50k DeepSeek scan：¥8.972260；50000 successes，无failures，zero prefix-cache hits。两sizes的所有policy costs通过同一cache独立记账，replay新API calls为0。
- 50k结果：NN gate mean¥2.418188 /73.05% savings；Random gate mean¥2.512183 /72.00%。两者100/100达标且无full fallback；direct policies全部census。
- Nested10k：NN gate savings26.27%，Random29.45%，方法ranking逆转。保留这一结果，不因新pool结果改candidate或只挑表现好的seed。
- 所有frozen hashes、data exclusions、50k real responses、840次stage masks /costs /outputs /audit bounds，以及20条training trajectories的unrequested-label perturbation验证通过。
- Local phase time已测；cold /warm active-compute-rate sensitivity属于hypothetical计价，不能写成已测end-to-end monetary cost。当前没有测policy live latency。

[完整scale report](experiments/scale-query-report.md)提供comparison table、stage breakdown、per-model结果与可复现说明。后续0.1% /其他datasets /Jev均须分别预设protocol；本轮未启动这些额外runs。

## 18. 已完成：0.1% controlled sensitivity，全部失败结果保留

固定此前所有policy settings，构建10k /10 films及50k /50 films。按seed2026120806保留原1% positives的随机subset，在原film slots替换90 /450条新的non-films；保持99.1% records及位置、同source、原negative-class mixture。新450条negatives排除此前90,100条used IDs /normalized title /text；10k仍nested在50k。既有1% outcomes已知，因此本轮不是独立confirmation。

Protocol、source、inputs、embeddings在rare-policy evaluation前冻结；复用49,550条同config real responses，新增450条DeepSeek labels。20条training trajectories里17个LR fits、3个one-class failures，5 training seeds ×21 audit draws ×4 policies ×2 sizes=840 runs。Primary每policy100 runs，original-five单列，failure /census均保留。

所有runs均census、API savings=0。Full scan和完整pipelines的reference precision：10k62.5%、50k73.53%；recall100%，共同90% /90% targets未达标。所有可训练gate的pre-audit oracle recall也低于90%，因此不是仅因audit保守而耗尽labels。原targets、oracle、threshold和budget没有调整。

新增API usage valuation¥0.080610；真实requests450，failures0。Frozen hashes、row overlap与replacement、50k cached real responses、840次cost /quality /audit provenance、未查询label扰动检查均通过。Local compute仍单列，不将0%API margin误写成total-cost payoff。[完整report](experiments/rarity-query-report.md)包含paired1% /0.1% table与全部failure records。

## 19. 已完成：五档prevalence与discovery A/B

按[新增前冻结的plan](rare-positive-ab-plan.md)，10k /50k各比较1%、0.5%、0.2%、0.1%、0.05%，固定training1000 /initial100 /C10 /gate0.030 /原audit。Random /NN原1%与0.1%比较复用；新增三个levels与全部Query-guided比较，共4620个新policy runs、110条trajectories（99个fits、11个one-class failures）。与旧结果合并共6300个policy cells，逐row ledger与unqueried-label isolation验证通过。

50k的1%与0.5%：所有三种gate methods均100/100满足reference targets；NN分别省73.05%与56.62%，Random72.00%与47.91%，Query-guided67.85%与52.60%。0.2%及以下没有任何reference-qualified gate run：0.2%的Query-guided虽省22.13%，precision仅85.77%。10k /0.5%仅部分runs达标，不能把mean cost降低等同稳定payoff。

各levels与sizes相互nested，是dependent sensitivity；固定gate公平隔离discovery差异，但不是各method独立优化后的最优ranking。Query-guided使用原8句descriptions与原embeddings，没有加入curated100。当前threshold没有根据这轮结果修改。

实际只新增25个successful oracle responses，valuation¥0.004492；50,450个old responses复用。完整cold setup未重测，local timings与API-only cost分开报告。下轮建议budget1000 vs2000（未执行），随后跨dataset与Jev；oracle reference-quality失败需单独诊断。[完整report](experiments/rare-positive-grid-ab-report.md)保存全部结果与边界。

## 20. 已完成：budget1000 vs2000固定policy A/B

按[预先冻结的plan](training-budget-ab-plan.md)，原10个settings /三种methods仅增加training至2000，150条trajectories的原1000-prefix一致。新148个LR fits、2个one-class failures、6300次policy replay通过逐row cost /quality /audit与label-isolation核验；旧6300次results hashes不变。

9个两budgets均100/100达标的gate pairs中7个mean API cost降低、2个升高；未扩大全部达标的tested settings。50k /0.5%：Random savings47.91%→52.88%，NN56.62%→55.01%，Query-guided52.60%→56.95%。Training2000缓解one-class failures（14→2），但0.2%及以下reference quality仍失败，不能将这些nominal savings当成功。

新增API支出0，local compute仍未计价；没有新data或threshold tuning。Quality /API savings heatmaps与完整stage accounting见[report](experiments/training-budget-ab-report.md)。Default未自动切换budget，后续重点仍是跨dataset与Jev evidence。

## 21. 已完成：19档budget grid

[Frozen plan](training-budget-grid-plan.md)固定19档100–5000，与原10个settings /三种methods交叉，其他policy不变。新增107100个runs、2550个training attempts（2220fits /330one-class）全部验证；原1000 /2000的12600次results复用。150条canonical trajectories共享causal prefixes，未引入新data、threshold或oracle。

Best tested budget依赖method：50k /1%的NN为1250（74.00% API savings）；50k /0.5%的NN仍1000（56.62%），Query-guided在5000上界达到62.63%。上界不代表已经找到真正最优点。所有budget3000+的training configurations可fit，但极rare reference quality仍失败，未扩大all-runs feasible settings。

新增API支出0，全部cache replay；local monetary cost未测。Quality /cost heatmaps、curves、全部失败records及best-on-grid选择边界见[report](experiments/training-budget-grid-report.md)。不自动按同pool的最低值改全局default。

## 22. Retrospective LR与stage diagnostics

原19档settings保持不变。已补固定既有20k /1% evaluation的LR metrics、同一untrained rows的routing /audit corrections，以及cost decomposition。Retrospective views用于解释原结果，不用于重新选择default或声称新的confirmation；one-class N/A与valid denominators保留。见[diagnostic report](experiments/lr-stage-diagnostics-report.md)。
