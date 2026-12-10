# Project sync: proposal → experiments → evidence → deliverables

[项目研究总览 · 核心问题、实验设计、跨任务结果和 break-even](research-summary.md)

Toxic 双阈值 routing 已用缓存完成验证。38,642 条独立评论上每次执行省 16.6%，计入开发开销处理现有全部 49,880 条省 11.4%，新增 API 支出为 0。[完整结果和成本口径](experiments/toxic-routing-optimization.md)

<!-- workplan-status -->
## 本轮已完成

J5 共取得 574,866 个 row/filter 的 DeepSeek 回答，覆盖 DBpedia、Toxic、Jigsaw 和 Banking77。真实 oracle 和 human-label control 已在同一批表上重放。训练、routing、audit 和 fallback 均记录 cache-hit input、cache-miss input 和 output tokens。主表采用统一空闲价，另有统一高峰价对照。实际支出只计本机 response ID。原 film 10k 的五个 S6 runs 已逐项复现。

[本轮主要发现与费用](experiments/workplan-results.md) · [Paper draft](experiments/workplan-paper-draft.md) · [统一 token 费用表](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/token-payoff.csv) · [完整方法比较](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/method-comparison.csv) · [本轮核验 · verification.json](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-workplan-no-jev-v1.zip)
<!-- /workplan-status -->

历次报告、原始数据、逐条模型输出、费用和本地归档位置见[实验报告与数据底稿索引](experiment-evidence-index.md)。

Toxic prompt B 已扩到 49,880 条。先用 10,000 条选设置，再用独立的 38,642 条验证，Random、NN、Query-guided 分别省 13.84%、14.52%、14.09% 的 API 费用，5 个 training seeds 各自的平均 Precision / Recall 都在相对 Full B 的 2 个百分点范围内。沿用原 pilot 的 Query-guided 配置则查遍全表，节省 0%。同一 NN 配置在 40,000 条、0.1% positives 的受控 query 上省 14.67%，3/5 个 seeds 在范围内。[扩样结果、费用、误报和漏报](experiments/toxic-b-scale-results.md)

新版 Toxic prompt 的四种 LR proxy 已在同一批 1,200 条上比较。相对 Full B，若 5 个 training seeds 各自的平均 Precision 和 Recall 都最多下降 2 个百分点，Random、NN、Cluster-bandit、Query-guided 观察到的最高 API savings 分别为 8.85%、11.85%、9.27%、14.66%。放宽至 5 个百分点时，Query-guided 可省 28.15%。[实验结果、费用与图](experiments/toxic-prompt-b-payoff.md)

Toxic prompt A/B 已完成。在同一批 1,200 条评论上写明人工投票规则后，DeepSeek 的 Precision 从 20.43% 升至 26.94%，Recall 从 83.19% 降至 70.80%。2,400 次真实调用共约 ¥0.44。两版 prompt 都未达到 90% Precision / 90% Recall。[原 prompt、配对实验和逐条结果](experiments/toxic-prompt-ab.md)

Toxic Conversations 的后续分析已把原始人工投票、NN 选到的 training examples 和逐阶段费用对齐。在自然比例的 49,880 条评论上，Full DeepSeek scan 的 reference Recall 为 85.10%，这也是当前 routing 方式能达到的上限。默认 routing 占 API cost 的 97.3%。[完整分析、样例与图](experiments/toxic-deep-dive.md)

更新日期：2026-12-09。最新状态：**DBpedia plant与Toxic Conversations的真实Full scan、Random /NN、standalone LR与routing /audit cost比较已完成并核验**，见[跨dataset结果](cross-dataset-results.md)与Section24。新增10个settings、100个model attempts、4,200次policy replays；新增已知API usage cost约¥18.0417。原film的19档budget grid、90% /90% targets及default不变。这是首轮实验记录。组员的 [handoff](project-materials/team/team-handoff.md) 和 [work plan](project-materials/team/work-plan.md) 已找回；本机复测设置见 [DECISIONS](project-materials/team/DECISIONS.md)。

**当前采用：NN discovery + frozen MiniLM + LR C=10 /balanced + training1000 + routing threshold0.030 + 原audit。** Score <0.030暂时no，其余unknown rows交给DeepSeek，再audit。已固定[当前配置 · next-confirmation-candidate.json](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-dbpedia-film-10k-p001-v1.zip)；[threshold表格与曲线](experiments/threshold-grid-report.md)保留为selection evidence。以下历史sections不覆盖此默认选择。

此前完成的[film LR /stage /cost diagnostic report](experiments/lr-stage-diagnostics-report.md)复查2,860个model attempts、57,200次primary gate runs，并回查历史295条model records、315条routing policies和24档threshold；该回顾性诊断本身新增API支出为0。新plant /toxic实验则各使用新的20k evaluation，分别报告LR单独效果与最终query效果，API费用另见Section24。历史sections的进度描述按当时状态记录，当前状态以此入口和最新section为准。

**这是当前研究的同步入口。** 原始依据为用户提供的 [CS-GY 9223 proposal](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/project-proposal.pdf)。具体实现参数见 [payoff pilot plan](payoff-pilot-plan.md)，API budget assumptions 见 [full-scan cost estimate](full-scan-cost-estimate.md)。原 PDF 保持原样；本文明确区分 original proposal、当前 scope 和尚未覆盖的 claims。

## 1. 整体 research story

我们要在一张表里找出符合自然语言 predicate 的 rows，例如 film descriptions 或含 threat 的 comments。Full LLM scan 对每条 row 调用 LLM；proxy 方法先让 LLM label 一部分 rows，再训练便宜的 classifier 处理其余 rows。

当 positives 很 rare 时，random sampling 可能找不到足够的 positive examples，proxy 会漏掉匹配项。Improved discovery 可能帮助找到 positives，但它本身有 overhead；为了知道 proxy 是否足够可靠，还要支付 independent audit cost。Audit 未通过时发生 fallback，此前的 setup / training cost 也不会消失。

所以我们研究的是：**在相同 quality requirements 下，完整算账以后，proxy 到底什么时候有 payoff，以及 discovery 和 audit / fallback 如何改变这个结果。**

原 proposal 的核心定位继续保留：

> Building on existing proxy systems and TAR cost analyses, we study how rare-positive discovery and quality certification affect the break-even behavior of semantic filtering under an LLM-specific cost model.

Contribution 的落点是 empirical evidence、完整 cost accounting 和 observed break-even conditions。当前没有预设某个 sampler 必须赢，也没有提出新的 foundation model 或声称现有 literature 从未研究过这些问题。

## 2. 当前 research question 与比较对象

**RQ：**在固定 precision / recall targets 下，query-specific proxy 的 end-to-end cost 相比 Full LLM scan 和现成 decision model 如何变化？Dataset size、positive prevalence、discovery strategy 和 audit / fallback 分别起什么作用？

当前真实 LLM oracle 已确定为 **DeepSeek V4.1 Flash non-thinking**。Full scan、training labels、audit、fallback 使用同一 oracle configuration；dataset reference labels 独立用于最终 evaluation。

| Strategy | 在研究中的角色 |
| --- | --- |
| Full DeepSeek scan | 直接执行的 reference cost / quality；不是保证正确的 ground truth，也不是 cost ceiling |
| Random-sample LR proxy + audit / fallback | 最基本的 query-specific proxy baseline |
| Discovery-oriented LR proxy + 相同 audit / fallback | 固定 classifier，只改变 training rows 的选择，检验 discovery 的净价值 |
| Jev-only，以及 Jev + audit / fallback | Teammate 负责的现成 decision-model comparator；检查是否需要 query-specific training |

目前扩展比较的是Random、nearest-neighbor expansion与Query-guided；simplified cluster-bandit及simulated human curation保留为早期development diagnostics。Qwen / QLoRA 不在当前必做 scope；不新增一个 small-model training research part。

## 3. 实验分别用来支撑什么

| Experiment | 怎么做 | 要检验的问题 | 需要拿到的 evidence |
| --- | --- | --- | --- |
| E0：Pipeline smoke | 一个 DBpedia film setting，跑通 Full scan、Random LR、audit / fallback 和 ledger | 实现、label isolation、metrics、cost accounting 是否正确 | 第一张完整 comparison table；这是工程验收，不是最终 research conclusion |
| E1：Random-proxy payoff | 在固定 predicate / protocol 下改变 N、prevalence、training budget；比较 Random LR 与 Full DeepSeek | 普通 proxy 在哪些 observed settings 达标且有 savings，在哪些 settings 失败或更贵 | Quality / budget curves、zero-positive 与 fallback frequency、cost ratio vs N / prevalence |
| E2：Discovery comparison | 同一 pool / embeddings / LR / oracle / audit，paired seeds 比较 Random、cluster-bandit、nearest-neighbor | Improved discovery 是否降低 quality-constrained total cost，是否改变 feasible / profitable region | Positive yield diagnostic + 完整 cost / quality paired comparison；两者必须一起看 |
| E3：Audit / fallback accounting | 同一 frozen proxy output，记录 audit 前、audit 后、fallback 后的 quality 与累计 cost | Audit 是否可靠识别不达标 outputs；它与 fallback 分别消耗多少 savings | Stage cost breakdown、audit acceptance / fallback、quality changes、audit validity diagnostics |
| E4：Jev comparison | 对齐同一 rows / predicate / targets，接入 teammate 的 predictions 与真实 usage | 如果现成 decision model 已便宜且达标，proxy training 是否还有额外收益 | Jev-only 与 Jev+audit 的 cost / quality rows，进入相同 overall comparison |

**E1 回答“有没有 payoff”；E2 回答“discovery 能否改善 payoff”；E3 解释“为什么有或没有 payoff”；E4 检查结论在一个现成 decision-model comparator 面前是否仍成立。**

E2 中，找到更多 positives 只是 mechanism diagnostic；若 sampler overhead 或 audit 抵消了 savings，结论应是没有 net payoff improvement。选择主要 candidate 使用 development results，不能从 final test 或最好的单个 seed 反推选择。

E3 的 audit-before output 是 diagnostic，不是与完整 pipeline 自动具有相同 certification 的免费 baseline。可对 fixed predictions 和已缓存 oracle labels 重复 audit sampling，检查 false acceptance 与 confidence-bound behavior；少量 paired seeds 本身不足以验证 95% coverage。若 common audit 很保守，只能将结论归于该 protocol，不宣称所有 certification methods 都如此昂贵。

## 4. Original proposal hypotheses 如何对应

以下是对照记录，不把 current pilot 冒充原 proposal 全部承诺的完成。

| Original hypothesis / commitment | 当前对应 | Evidence boundary / 后续处理 |
| --- | --- | --- |
| H1：positives per subtype 比 prevalence / sample size 更能预测 failure；sample-derived signals 能预测 failure | E1 记录 prevalence、budget、observed training positives、quality / fallback | 当前 12 settings 没有独立控制 subtype count / separability，不能完整验证原 H1，也不能把 embedding clusters 直接称为真实 semantic subtypes。若保留该强 claim，需补 controlled experiment 与 held-out prediction evaluation；否则在 final report 收窄为 observed failure conditions |
| H2：discovery 在 rare regime 用更少 labels 达到相同 quality，优势在高 prevalence 减弱 | E2 同时检查 label efficiency 与 total cost | 当前 DBpedia 只控制 1% / 0.1%，可以检验 rare regime；关于优势随 prevalence 上升而减弱的 claim，需要补高 prevalence control points。当前主结论优先回答 net savings，不仅是 training-label savings |
| H3：certification labels 超过 training labels，因而 proxy 不再划算 | E3 分成两个独立检验：audit 是否比 training 贵；完整 pipeline 是否比 Full scan 贵 | Audit dominance 不逻辑蕴含没有 payoff。必须直接计算 total cost，允许 audit 比 training 贵但 proxy 仍省钱，也允许 training / preprocessing 很贵而 audit 很便宜 |
| 独立控制 prevalence、subtype、separability、label quality 的 benchmark | 当前控制 N / DBpedia prevalence；其他因素固定或作为 diagnostic | 当前 scope 不声称已完成四因素独立控制。Gold replay 是 perfect-reference-oracle diagnostic，不等于两个真实 LLM 的对比 |
| TAR baseline、wildlife / BEIR 等 evaluations | 当前暂不在 pilot；Jev 是新增 comparator | Jev 不是 TAR 的等价替代。最终没有实现 TAR 或相关 datasets，就要在 final report 明确 scope reduction，不写成已完成 |
| 复现 Chung 等原论文结果 | 当前是共同 LR baseline 的 adaptation | 没有使用原 protocol 完成对应 reproduction，不能称为 reproducing published results |

原 proposal 中的 research direction 保留；与当前实现不一致的具体承诺列在这里，不能通过改变名称默默视为完成。提交版 PDF / Overleaf 此次未修改。

## 5. Data、variables 与公平比较

第一轮为 3 datasets、4 predicates、12 settings：

| Dataset | Predicates | N | Positive prevalence |
| --- | --- | --- | --- |
| DBpedia-14 | film、plant | 10k / 50k | controlled：1% / 0.1% |
| Toxic Conversations | toxic | 10k / 50k | natural，记录实际比例 |
| Jigsaw | threat | 10k / 50k | natural，记录实际比例 |

DBpedia 的 reference labels 来自 ontology-derived benchmark；不要把所有 datasets 的 labels 都笼统写成 human annotation。Controlled pools 固定 negative-class mixture；其他 datasets 保留 natural subsets，不反复挑选有利 samples。

共同 defaults：precision>=0.90、recall>=0.90；training label budgets 200 / 500 / 1,000；initial 100 计入 budget；5 paired seeds；相同 frozen embeddings + class-weighted LR；audit protocol、threshold policy 和 row IDs 对齐。具体实现以 pilot plan 为准。

**质量与成本的判定：**

- Precision / recall 对同一完整 query pool 的最终输出计算，并与 reference labels 比较。Full DeepSeek 和 Jev 自身也接受质量检查；不达标结果标为 infeasible，不靠低 cost 成为 winner。
- DeepSeek-based audit 提供 oracle-relative certification；它与对 reference labels 的正确性是两个指标。
- Cost 包括 embeddings / preprocessing、label acquisition、sampling、training / inference、audit、fallback。Full fallback 复用已有 labels；在 Full scan 基础上还有已经发生的 overhead，因此 total cost 可以超过 Full scan。
- 每个 strategy 单独计 logical cost；研究阶段共享 result cache，减少真实 API 支出。API prefix cache 是另一层优化，不能把每条不同 row 当成免费 cached input。
- Dollar comparison 需要实际 token usage 和明确的 local-compute valuation。未计价的 local runtime 单独报告，不能默认为零；cold / warm conditions 分开。
- Official test / confirmation pool 在 policy 冻结后使用。Zero-positive、one-class、audit failure 等 runs 均保留；不只报告成功 runs。

12 settings 是第一轮 coarse map，不足以声称精确定位所有 break-even thresholds。若观察到 crossing，可在 development 阶段补附近 N / prevalence points；若要保留 original H2 的趋势 claim，可补 5% / 20% 等 high-prevalence controls。新增 grid、available counts 和 budget 先记录，再冻结 final confirmation protocol；这些额外 runs 不包含在现有 360k-evaluation cost estimate 内。

## 6. 最后必须做出来的东西

| Deliverable | 内容 | 在 final report 中支撑什么 |
| --- | --- | --- |
| 可复现的 experiment pipeline | Data / predicate manifests、固定 configs / seeds、oracle cache、proxy / audit / fallback、row-level outputs、cost ledger | 结果可核查、可重复运行 |
| Overall comparison table | 每个 setting / strategy 的 precision、recall、F1、cost、latency、feasible status、seed variability | 哪些策略达到相同要求，以及达到要求的实际代价 |
| Break-even map | 按 dataset / predicate 分 panels，在 tested N / prevalence points 标出可行方法的 cost 与 savings | 在我们测试的 conditions 下，proxy 什么时候有 payoff；不强行插值得出未测 thresholds |
| Discovery 与 cost-breakdown figures | Positive yield、quality-vs-budget；preprocessing / training / inference / audit / fallback 各项 cost | Improved discovery 是否有 net benefit，以及 savings 的来源或消失原因 |
| Final report + presentation | Motivation、related-work positioning、protocol、结果、mechanism analysis、limitations、可复现说明 | 一个以 evidence 支持的 cost-payoff research story |

可报告的结论包括：某些 settings 下 proxy 更省；更好的 discovery 没有降低 total cost；audit / fallback 抵消 savings；便宜的 Full DeepSeek 或 Jev 已足够有竞争力。结果方向未知，不预先填结论或承诺 universal winner。

最终 summary 的句式应当是：在明确的 dataset / predicate / N / prevalence / oracle / quality targets 下，strategy A 的 cost 为多少，相对 reference 是否有 savings，主要由哪项 cost 决定，结论在哪些范围成立。若 seeds 的差异不足以区分方法，保留不确定结果。

## 7. Milestones 与当前进度

| Milestone | 工作 | 完成标准 |
| --- | --- | --- |
| M0：第一个完整 experiment | 一个 DBpedia film pool（10k、1%），短 gold smoke 后完成 DeepSeek vs Random LR 的真实 usage comparison | Pipeline 正确；拿到第一张真实 cost / quality table。它只是起点 |
| M1：Baseline map | 扩到 12 settings，先完成 Full DeepSeek / Random LR；同步对齐 teammate 的 Jev artifacts | 初步 feasible / profitable regions；baseline failures 和 cost breakdown 可解释 |
| M2：Mechanism comparisons | 加入两个 discovery candidates；同协议做 E2 / E3；接入 Jev comparison | 能回答 discovery 是否改善 net savings、audit / fallback 起什么作用 |
| M3：Confirmation 与 final deliverables | 明确尚未覆盖的 proposal claims；冻结 protocol，运行预留 confirmation，汇总 figures / report / presentation | Claims 与 evidence 一致，交付可复现的结果 |

当前已完成 proposal / scope 整理、oracle choice、初步 API budget estimate，以及 100-row DeepSeek engineering smoke。Workspace 已有 smoke runner、固定 diagnostic inputs、100 条 cached responses / usage 和 offline replay results；10k / 1% pool、Random LR 与共同 audit / fallback 已实现并运行，见 Section 10；其他 datasets / Cluster-bandit / Jev 尚未完成；NN development diagnostics 已完成，见 Section 11。Token 仅在运行时读取，不写入文件。Teammate 的 Jev results 尚未接入此 workspace，这不代表其个人任务没有进展。

下一项工作是复核已完成的 M0 results、完善 local compute valuation，并扩展其他 settings / discovery comparisons。后续每次更新此同步文档，都分别标明 planned、implemented、run 和 evidence-supported，不把写完 plan 当成完成 experiments。

## 8. Jev 实验指南：teammate 的具体任务

目标是检验：**现成 Jev 能否直接达到 quality targets、花费多少；接入同一 audit / fallback 后，是否仍比 Full DeepSeek 或训练 LR 更划算。** 第一轮不训练 Jev，也不新增 calibration-fitting task。

### Step 1：拿同一份 data / predicate manifest

先做 DBpedia film，N=10k、positive prevalence=1%；必须与 Full DeepSeek / LR 使用完全相同的 row IDs、text、predicate definition。Film predicate 判断 description 的主体是否是 film，不是文字中是否提到了 film。随后扩到同一 12 settings；不为 Jev 另抽一份较容易的 pool。

Model input 只有 row text 与 predicate instructions，reference labels 留给 evaluator。Prompt 可先用独立 development examples 检查理解，之后冻结；不能看 final gold 后反复改 prompt / threshold。

### Step 2：调用一次 Jev，保存每条 row 的 P(yes)

官方 yes/no primitive 是 `Noul`，返回 `answers.<question_id>.noul`，即 P(yes)；该 primitive 没有单独的 `confidence` field。不要把不存在的 confidence 填成 1，也不要把 P(no) 当成 P(yes)。[Noul docs](https://docs.typesafe.ai/primitives/noul)、[API schema](https://docs.typesafe.ai/api/system-one)。

固定 versioned model ID，例如本次查到的 `jev-1.14.0`。先对约 100 rows 检查 schema、mapping、usage 与 latency，再运行整个 pool。一个 request 一条 row、一个 predicate，是第一版最容易复核的条件。并发参数固定并记录；失败 rows 必须重试或标为 failure，不能从 evaluation 中静默删除。

请求示意，发送到官方 `POST https://api.typesafe.ai/v1/systemone`；这是 request example，尚未执行：

```json
{
  "model": "jev-1.14.0",
  "state": "<row title and description>",
  "questions": {
    "matches": {
      "type": "noul",
      "instructions": "Is the entity described in this row a film?"
    }
  }
}
```

读取 `answers.matches.noul` 作为 `p_yes`。若尚无 teammate 已冻结的 threshold，第一版用 tau=0.5，`predicted_label = p_yes >= tau`；若已有冻结值，保留并记录该值。这是本项目 pilot policy，不是官方保证达到 90% precision / recall 的 threshold。

同一固定 configuration 的 row-level outputs 缓存复用；无需因 5 个 audit seeds 重复支付 5 次 Jev full scan。不同 model / prompt / text-preprocessing configurations 是不同 cache entries。后续多 rows / 多 predicates batching 可作为单独配置评估，保留 request-level usage，验证 row mapping 与 quality，并避免同一 request 被重复计费。

### Step 3：先交 Jev-only results

用 reference labels 计算 TP / FP / TN / FN、precision、recall、F1、FPR；同时记录 N、positive count、prevalence 和 threshold。再报告 total billable input tokens、API dollars、full-pool wall-clock、request latency distribution 与 failure / retry counts。

2026-12-07 官方价格为 $0.042 per 1M input tokens，output tokens 当前免费。Cost 按 API `usage.input_tokens` 与实际 billing 汇总，不只统计 row text 长度，也不把 call count 直接当 dollars。运行时重新核对 price，保存 price snapshot。是否被计费的失败请求无法确认时注明未知，不无条件记零。[Models / pricing](https://docs.typesafe.ai/models)。

第一份 table 的核心列为：`dataset, predicate_id, N, prevalence, threshold, precision, recall, F1, FPR, input_tokens, api_cost_usd, wall_time_seconds, failed_rows`。全部成功且达到 targets 才标为 quality-feasible；没有 positives 或 predicted positives 时，把 undefined metrics 按预先定义规则标出。

先保存全部 scores，因此可以离线画 PR curve / Average Precision，或做 calibration diagnostic，而不重新调用 Jev。若以后要选择新 threshold，只用允许的 development data，记录 label / selection cost，audit 前冻结；不能用 final test 上最好的 threshold 作为可部署结果。

此前截图里的 recall / FPR / precision table 可以保留。Primary result 使用当前 pool 的 observed precision；按其他 prevalence 推算的值明确写 projected precision。Observed 0 FP 要同时报告 negative denominator，不能推断真实 FPR 必然为 0。

### Step 4：由共同 pipeline 接 Jev + audit / fallback

第一步的 Jev-only outputs 保留；第二个 policy 从同一 frozen outputs 开始，使用 pilot plan Section 5 的共同 audit。分别在 predicted-positive / predicted-negative strata 抽 independent samples，用 DeepSeek non-thinking 获取 oracle labels，检查 precision / recall bounds；未通过时按统一规则继续 audit 或 fallback。

Jev 没有 query-specific training labels，初始 K=0。Fallback 只处理尚无同一 DeepSeek label 的 rows。不能只检查低-confidence rows 或 Jev 判 yes 的 rows，就宣称没有漏掉 positives；高-confidence no 也可能错误。

`total_cost = Jev_inference + audit_DeepSeek + remaining_fallback_DeepSeek + required_local_overhead`

对 Jev-only 和 Jev+audit 分别计算 reference-label quality、cost、audit pass / fallback。DeepSeek audit 仍只提供 oracle-relative certification。Jev 的 probabilities 或厂商 calibration 描述不能代替当前 dataset 上的 quality evaluation。

### Step 5：交接文件与分工

- **Teammate 先交：**row-level scores / predictions、完整 request usage / timing / retries、固定 model / predicate / prompt / threshold configs、一张 Jev-only metrics table。
- **主项目统一接：**相同 audit / fallback、paired audit seeds、DeepSeek cost ledger，与 Full scan / LR / discovery 的 overall comparison。无需 teammate 另写一套 audit method。
- Row-level 最少包含 `row_id, content_hash, predicate_id, pool_id, p_yes, predicted_label, threshold, model_version, prompt_hash, request_id, status`。Usage / timing 以 request ID 关联，保证每个被计费 request 只汇总一次；同时保留原始响应用于复核。

最后的 overall table 要有两行 policy：**Jev-only** 和 **Jev + audit / fallback**。我们需要回答的不只是 Jev 的 F1，而是在相同 quality requirements 下，它的完整 cost 是否有竞争力。

## 9. 已运行：initial DeepSeek smoke

2026-12-07 已完成真实 API engineering check，详细记录见 [Smoke report](experiments/smoke-report.md)。

| Item | Observed result |
| --- | --- |
| Data | DBpedia train 的 100 条 unique rows；10 films / 90 other entities，diagnostic convenience sample |
| Oracle | `deepseek-flash`、non-thinking；100 个 classification requests，无 failures / retries |
| Output / accounting | 100 / 100 yes/no、non-thinking、usage checks passed |
| Reference agreement | TP=10、TN=90、FP=0、FN=0，仅描述这批 selected examples |
| Token usage | 17,198 input、100 output；API prefix-cache hit tokens=0 |
| Usage-based API cost | 按中国区 off-peak list-price estimate ¥0.017598，非 invoice，不含 local compute |
| Local replay | 100 cache hits、0 new API calls、¥0 incremental API cost |

**可以支持：**API / data mapping / output parsing / usage accounting / local result reuse 正常。**尚不能支持：**rare-positive performance、quality certification、proxy payoff 或 Jev comparison。该 smoke 的 prevalence=10%，不是主实验的 1%；不能把 100 条全部正确写成 general quality guarantee。

本轮没有观察到 API prefix-cache savings，具体原因未定位；正式预算暂保留 uncached-input assumption。该 smoke 后已完成 10k / 1% pool 与 Random LR / audit 的 pilot comparison，见 Section 10。

用户已指定后续 DeepSeek cost 使用官方中国区 **CNY** 报价。单个 10k / one-predicate pool 按 smoke 平均 token usage 估算约 ¥1.76 off-peak / ¥3.52 peak；建议先预留 ¥15 API working budget，详见 [当前 CNY 预算与时段](full-scan-cost-estimate.md#0-当前执行口径cny-与-10k-pilot)。实际请求跨 peak / off-peak 时分段记价，已有 smoke cache 不因改用 CNY valuation 而重新请求。

## 10. 已运行：10k Full scan + Random LR / audit

详见 [10k pilot report](experiments/pilot-10k-report.md)。10k rows / 1% positives，Full DeepSeek precision=97.03%、recall=98.00%，successful API usage 按 CNY off-peak 计 ¥1.798081；6 次 connection failures 重试成功，失败请求扣费未核实。

Random LR：5 seeds × 200/500/1000 training budgets，共 15 个 policies；全部 fallback，最终 API logical cost 都回到 ¥1.798081，加上 local overhead。本地 replay 无新增 API calls。当前 fixed LR / threshold configuration 未显示 payoff；不泛化到其他方法或 settings。Frozen MiniLM 的 model revision 与 embedding / audit protocols 已落盘，compute 已计时但尚未赋予 CNY rate。

**Metrics 解读：**上面的最终 97.03% precision / 98.00% recall 来自 fallback 后的 Full DeepSeek labels，不是 LR quality。例：seed=11 / budget=1,000 的 pre-audit pipeline 为 75.65% precision / 87.00% recall。14 个可训练 runs 的 audit 已推进到 full census，另 1 个 one-class run 直接 fallback。实际付费只扫描本次 10k pool 一遍；15 个 proxy runs 都使用 cache。报告 / CSV 已区分 pre-audit 与 final outputs，不能把相同 final metrics 解读为 LR 与 DeepSeek 性能相同。

M0 的 data / full scan / random proxy / audit 链路已跑通；仍需完善 local compute valuation 与 full matrix 扩展。NN 的后续 development comparison 见 Section 11；Cluster-bandit / AI curation 及新的 reference-only evaluation 见 Section 12。其他 datasets、Jev、新 query 的 oracle / audit confirmation 尚未运行。

## 11. 已运行：LR diagnosis 与 NN candidate

2026-12-08，复用原 oracle cache，新增 API calls=0。详见 [LR diagnosis report](experiments/lr-diagnosis-report.md)。

Random 在 1,000 labels 中只有 7–10 oracle positives；C=.1/1/10/100 或 full-pool optimistic threshold sweep 都不能使这些 runs 同时达到 90% precision / recall。错误常把 film-related entities 当 film；这不是仅换一个 threshold 就能解决的问题。

同一 budget 下，NN discovery 获得 85–90 个 oracle positives。NN+C=1 仍失败；NN+C=10 在这一个 development pool 的 5 seeds 中均在 80% audit checkpoint pass，累计 8,200–8,201 labels，mean API cost ¥1.4733744，API-only savings=18.06%。Final reference precision 95.10%–97.03%、recall 97%–98%。Targets / audit rules 没有放宽。

这是 query output（known oracle labels + remaining proxy predictions）的改善，不是 standalone LR accuracy 的保证；local compute 尚未计价，candidate 是在该 development pool 上选出的，尚无新 query 的 oracle / audit confirmation。随后完成的新20k standalone LR evaluation 与 Cluster-bandit comparison 见 Section 12；Jev 仍 pending。

## 12. 已运行：AI curation 与自动选择 training examples

详见 [Curation study report](experiments/curation-study-report.md)。新增付费 API calls=0；所有 acquisition 使用原10k cache，新增20k official-test records（200 reference films）只用于 LR 的独立 reference evaluation，没有做 DeepSeek full scan / audit。

AI curator 阅读180条不含 labels / source classes 的候选文字，固定选择100条：36 films、44 hard negatives、20 ordinary negatives；逐条理由已保存。主要对照统一用 DeepSeek labels；这100条 AI labels 与 DeepSeek 完全一致。两个 AI variants 分别用 Random 或 NN 补充到共同 budget，不是1000条全部手选，也不是实际 human study。

共同 frozen MiniLM、LR C=10、threshold=.5；budgets100/200/500/1000，5 paired seeds。方法包含 Random、NN、50-cluster Thompson bandit、query-guided positive / hard-negative selection、AI100+Random、AI100+NN；共120个 policy cells，114个可训练。所有方案与 AI choices 在查看新 evaluation results 前冻结；没有根据新 test 调参。

Budget1000 的新20k standalone LR mean precision / recall：Random75.7%/68.7%；NN75.8%/92.6%；cluster-bandit65.5%/95.8%；query-guided76.0%/92.0%；AI100+Random71.6%/91.3%；AI100+NN77.0%/94.5%。全部0/5同时达到90%/90%。Improved selection 主要改善 recall，不能写成已经解决 standalone LR quality。

原10k完整 query 的 API-only cost：NN约¥1.4734、query-guided约¥1.4730、AI100+NN约¥1.4733，对比 Full scan¥1.7981；三者均在80% audit checkpoint 停止，约18% API-only savings。Random、cluster-bandit、AI100+Random最终都用完10k labels，没有 savings。Cluster-bandit 虽然得到94–95个 training yes，多于 NN 的85–90，却没有更好 payoff。

AI curation / local compute 尚未计价，每次 query 剩余 API margin 仅约¥0.325；不能声称 end-to-end monetary savings。新20k只检查 unseen-example quality，未验证新 query 的 payoff，也不是 N-scaling comparison。后续优先保留 NN 和 query-guided 做新 query 的 cost confirmation，再扩 N / prevalence / datasets；AI curation 和 cluster-bandit 保留为解释机制的对照。该20k已经用于比较，后续若据此调整方法，需要新的 evaluation data；构建未来 confirmation pool 时排除本20k、原 development / smoke 的重复 records。

复核：原30个 Random / NN policies 重现；120个 policies 的 charged rows / cost / output provenance 与 test metrics 已检查；10,167个原 artifacts hashes 未变。详见 report 的 reproduction links。Windows context bundle 同步包含代码、curated examples、new evaluation inputs / embeddings、完整结果与图表；原始 source parquet / model weights / credentials 不包含在包内。

新增 [逐次详细数据](experiments/curation-detailed-results.md)：展开全部30个 budget1000 runs、100/200/500/1000的120次 flat CSV，以及 budget1000各方法的2,615条 error occurrences（跨 method / seed 可能重复，不是独立 records 数）。小 budget 的 undefined precision 与 one-class cases 明确保留，并列出每个 mean 的有效分母。此更新只导出既有结果，没有新训练 / API calls。

## 13. 已运行：score routing + 原 audit

用户同意测试 confidence 分工。详见 [Score-routing report](experiments/confidence-routing-report.md)。LR score 低于固定 threshold 的 unknown rows 暂时判 no，其余交给 DeepSeek；paid training answers 保留，再用原 audit 检查 auto-no 区域。没有自动 yes，也没有进行 probability calibration；score0.01不是已验证的99% confidence。

Random / NN / Query-guided × budgets200/500/1000 ×5 seeds ×7 thresholds，共315个 policy cells；复用旧10k cache，新增 API calls=0。新 study 前指定的 primary 是 NN1000 /threshold0.1；其原5次 mean API cost¥1.4764，与此前原 proxy¥1.4734相比没有改善。

探索的 NN1000 /threshold0.01，原5次 mean unique oracle rows6,146.4，mean API cost¥1.0992（比 Full scan¥1.7981少38.87%），final reference precision97.03%、recall98%。每次保留约3,800条 auto-no，非 full fallback；outputs 在本 pool 恰好与 Full DeepSeek 一致，但这些 rows 没有作为 deployment 的 oracle calls 计入。完整 row provenance 已验证。

追加固定5个 NN models ×20个 audit draws /model 的 sensitivity：原 proxy mean cost¥1.6261（savings9.56%）；gate0.1为¥1.3424（25.34%）；gate0.05为¥1.2377（31.17%）；gate0.01为¥1.0994（38.86%）。此前18%的 savings 只描述原5次，不可继续写成稳定期望值；这里也不是100个独立 datasets或95% coverage验证。

Gate0.01 提前查询更多 rows，但 auto-no 区域更干净，audit 能在50% checkpoint停止。它是从这批 development comparisons 选出的 next candidate，需冻结后在新 query 上确认。新的20k只复用了已知 scores做 gate coverage / missed-reference-film诊断，没有实际 LLM routing answers / audit / final-cost evidence。约¥0.70 API margin尚未扣 local compute；不声称 end-to-end monetary payoff。

此阶段的 [gate0.01候选记录 · gate-001-before-user-selection.json](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-dbpedia-film-10k-p001-v1.zip) 为 NN + C10 + training1000 + gate0.01 + 原 audit；当前默认已由Section16更新为0.030。保持 Full scan、原 proxy 与 Random gate 对照；Jev后续也考虑相应 score routing，避免 execution policy 不对称。Fresh pool排除旧10k / smoke /已用20k重复 rows，不在 confirmation上再调 threshold。

## 14. 已运行：用户提出的0.03 threshold

见 [0.03追加报告](experiments/threshold-003-report.md)。冻结已有5个NN1000 /C10 models，使用同一20个audit draws/model比较0.01、0.03、0.05。平均API cost分别¥1.099362、¥1.021089、¥1.237703，相对Full scan¥1.798081的API-only savings分别38.86%、43.21%、31.17%。新增API calls=0，未重新训练或改audit。

0.03平均使用5,692.4个unique oracle rows，保留约4,308条auto-no；100次均在50%audit通过，没有full fallback，final reference precision97.03% /recall98%。它比0.01少了提前routing的rows，又没有0.05在本pool上的额外audit负担。Local compute仍未计价。

0.03作为新增candidate保留，下一轮应在看fresh data结果之前固定0.01 /0.03 /0.05的comparison与selection规则；Section13的0.01 config保留为此前候选记录，本次未冻结或运行新的confirmation方案。不得声称0.03跨数据普遍最优，也不把固定5models的100次audit当独立datasets。

## 15. 已运行：step0.005的threshold sweep

用户要求扩大comparison。已完成[完整报告与曲线](experiments/threshold-grid-report.md)：0.000–0.100每隔0.005，加0.200 /0.500 /1.000 controls，共24个thresholds ×5个原NN1000 models ×20个原audit seeds =2,400次cache replay。Model /training IDs /audit bounds均不变；新增API calls与model fits均为0。

当前grid平均API cost最低仍为0.030：¥1.021089，较Full scan¥1.798081少43.21%。0.020为¥1.040207，0.025为¥1.027904，0.035为¥1.150878。0.025与0.030仅差¥0.0068/query；不同model各自的最低点为0.030 /0.035 /0.040，不能把平均最低点写成universal threshold。

0.005–0.030在100次audit中均于50%checkpoint停止。0.035有29/100次要到80%，mean routing比0.030少70.6条，但mean audit多791.43条，因此total cost反而上升。结论仍是routing与certification共同决定payoff。

2,400次最终reference precision /recall均达90%/90%；0.005–0.100无full fallback。0.500有32/100次census，1.000全部census且pre-audit certification不通过，不能以fallback后的quality声称proxy达标。0.030仍为97.03%precision /98%recall，保留约4,308个auto-no。所有savings为API-only，local compute尚未扣除。

500个既有runs准确复现，35个原routing artifacts未修改，2,400次paid masks /output provenance /cost ledger独立重建通过。当前只完成development sweep；下一步在fresh query前冻结candidate与comparison规则，新data不再逐次调threshold。本轮未启动新的paid scan或冻结新confirmation plan。

## 16. 用户决定：采用0.030作为默认threshold

用户已接受“测下来效果最好就用”，因此固定NN1000 /LR C10的routing threshold=0.030。Selection criterion是同一quality targets下、全部5个models各20次audit的最低mean API cost；没有按单个run或每个model分别挑threshold。原0.01配置已归档，当前配置明确记录0.030，原primary0.1与历史results保持不变。

选择依据：0.030 mean API cost¥1.021089，较Full scan¥1.798081少43.21%；reference precision97.03% /recall98%，100次均通过audit，无full fallback。Local compute尚未扣除，fresh-query confirmation仍pending。

保留[完整threshold表格](experiments/threshold-grid-report.md)用于report /presentation，解释routing减少与audit增加之间的cost变化。下一轮新data固定使用此candidate，按原quality targets检验payoff；fresh data不用于再次选择threshold。此次只更新选择与配置，没有新API调用或新的实验结果。

## 17. 已完成：新10k query的固定配置confirmation

用户要求用新data验证。已从官方test split固定一个新10k /100 Film /1% pool，seed2026120803；排除旧10k、smoke100、已用20k以及内部row ID、normalized text或title重复。新pool不用于调threshold、C、sampler、budget或prompt。Plan、comparators与evaluation code均在live scan前保存。

真实Full DeepSeek scan：10,000个unique successful responses，1,754,699 input /10,000 output tokens，prefix-cache hits=0，全部off-peak；successful usage valuation¥1.794699。共10,007 attempts，7次失败后重试成功，parse failures=0；失败请求billing仍unknown，planning reservation¥0.021168单列。Live scan约130.21秒。

冻结policy后在fresh query内重新获取计费training labels并训练LR。Random与NN均用相同5seeds /1000 labels /C10；比较direct classification与gate0.030，共10个新models。Primary summary预先固定为每个model20次audit，共100runs/policy；original-five另外保存。以下为primary summary：

| Policy | Mean API cost | API savings | Mean reference precision | Mean reference recall |
| --- | ---: | ---: | ---: | ---: |
| Full DeepSeek | ¥1.794699 | 0% | 98.04% | 100.00% |
| Random LR direct + audit | ¥1.794699 | 0% | 98.04% | 100.00% |
| Random LR gate0.030 + audit | ¥1.297798 | 27.69% | 98.03% | 99.57% |
| NN LR direct + audit | ¥1.733228 | 3.43% | 98.04% | 99.52% |
| **NN LR gate0.030 + audit** | **¥1.019001** | **43.22%** | **98.04%** | **100.00%** |

所有final quality均达targets。Random direct全部census且pre-audit certification未通过；NN direct有84/100次census，因此不能只看final quality判断payoff。Selected NN gate全部在50%audit通过，无full fallback；mean unique oracle rows5,694.8，约4,305条保留proxy decisions，outputs均与Full DeepSeek一致。这是hybrid pipeline结果，不是standalone LR quality。

Development selected-policy savings43.21%，fresh pool43.22%；本次支持该fixed policy在一个新DBpedia query上复现API-only payoff。它仍是1个fresh pool与5个training seeds，重复audit不是100个独立queries，不声称验证95%coverage或跨dataset普遍性。

Fresh embeddings约9.76秒MPS，NN sampler mean0.0886秒、fit+predict0.0072秒，API margin约¥0.7757/query；local compute未赋人民币rate，完整end-to-end monetary payoff仍需补充。420个policy replays没有新增API calls。完整report、CSV、mask /cost /output provenance及verification见[Fresh-query report](experiments/fresh-query-report.md)。下一步是N /prevalence /dataset expansion与Jev，而非在此confirmation pool重新调threshold。

## 18. 已完成：固定0.030的50k scale study

本轮固定DBpedia film /1% prevalence、training1000、NN与Random、LR C10、threshold0.030和原audit。新50k从unused train rows构建，排除此前40,100条records的ID /normalized text /title重复；预先从中分层抽出nested10k control。两个sizes共20个新models、840次policy replay，primary为每种policy 5 models ×20 audit draws。

| 50k policy | Mean API cost | API savings | Mean precision | Mean recall |
| --- | ---: | ---: | ---: | ---: |
| Full DeepSeek scan | ¥8.972260 | 0% | 96.51% | 99.60% |
| Random LR direct + audit | ¥8.972260 | 0% | 96.51% | 99.60% |
| NN LR direct + audit | ¥8.972260 | 0% | 96.51% | 99.60% |
| Random LR gate0.030 + audit | ¥2.512183 | 72.00% | 97.17% | 99.50% |
| NN LR gate0.030 + audit | ¥2.418188 | 73.05% | 97.13% | 99.42% |

所有完整pipeline runs满足reference precision /recall≥90%。Direct policies都付费处理了全部rows；两种gate policies均无full fallback。Metrics包括oracle corrections，不代表LR standalone quality。

NN gate50k平均training1000、routing3451.2、audit9110.2、fallback0，共13561.4 oracle rows。所有100次audit在unknown strata的20% checkpoint通过。Nested10k的NN需7382.0 oracle rows，audit在50%或80%通过，API savings26.27%；该control的Random gate savings29.45%，反而更高。

**Research implication：**较大pool在本protocol下有更强API payoff；50k上NN找到平均212个training positives，Random只有10.2个，但NN额外只省约¥0.094/query。Improved discovery不必然带来显著net benefit。不能把此前fresh10k的43.22%当成所有10k pools的固定savings，也不能宣称NN普遍优于Random。

本次真实新增50,000次成功API调用，无HTTP /parse failures；successful usage valuation¥8.972260，zero prefix-cache-hit tokens。50k live scan约271.82s。10k control与840次replay复用同一cache，不额外付费。Frozen source /inputs /protocol hashes、逐条cost /mask /output /metrics，以及unrequested-label perturbation检查均通过。

50k NN的measured cold active compute约44.30s，warm约0.92s；API margin约¥6.5541。已补hypothetical active-compute-rate sensitivity，但没有实际hardware monetary bill，API waiting /reserved-machine等overhead未计价，故主结论仍为API-only payoff。

**边界：**这是一个新50k pool与其nested10k control，不是两个独立confirmations；只有一个predicate、1% prevalence和同一audit。当前不根据这些新结果retune0.030。下一项建议是预设0.1% setting，继续观察rare程度如何影响payoff；Toxic Conversations、Jigsaw、Jev仍待接入。

完整[report与figures](experiments/scale-query-report.md)、[verification · verification.json](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-dbpedia-scale-10k-50k-p001-v1.zip)、[50k逐run ledger · policy-runs.csv](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-dbpedia-scale-10k-50k-p001-v1.zip)已保存。

## 19. 已完成：固定policy的0.1% rarity sensitivity

遵循用户“其他设置不变”：N10k /50k、training1000、initial100、batch10、20% random exploration、Random /NN、MiniLM、balanced LR C10、gate0.030、原audit与precision /recall90% targets全部保留。替换原1% pools中90 /450个film slots为同source的新negative rows，其余99.1% records及位置不变；新的10k仍nested在50k内。这是controlled sensitivity，不是independent confirmation。

| 0.1% setting | Full-scan logical API cost | Random gate /NN gate API savings | Final reference precision | Recall | Reference target passes |
| --- | ---: | ---: | ---: | ---: | ---: |
| 10k：10 reference films | ¥1.788534 | 0% /0% | 62.50% | 100% | 每个policy 0/100 |
| 50k：50 reference films | ¥8.973452 | 0% /0% | 73.53% | 100% | 每个policy 0/100 |

上述final quality也等于Full DeepSeek。Direct与gate两种execution均census；共20条training trajectories，17个LR fits，3个one-class failures，全840次replay完整保留并验证。

两个failure mechanisms分开：

1. **Proxy /audit failure：**所有可训练的gate policies的pre-audit oracle recall低于90%。50k NN可训练runs只有85.29%–89.71%，不能靠更多audit证明原frozen output合格；audit最终读完所有unknown rows。另有one-class runs直接fallback。Census意味着没有API savings，即使additional fallback labels因audit已读完全表而为0。
2. **Oracle reference-quality failure：**50k保留18个FP但TP从498降为50，precision=50/(50+18)=73.53%；10k的10 TP /6 FP对应62.5%。450个新增negatives未新增FP。Oracle-relative audit不能纠正oracle自身与reference的disagreement，因此full fallback也不保证reference targets。

这支持“在tested1% setting有API payoff、在同N的tested0.1% setting失去payoff且reference quality不可行”的条件性结论，不支持所有rare tasks或所有proxy methods都会失败，也尚未定位精确break-even prevalence。不能通过改reference labels、偷偷调threshold或删除zero-positive seeds挽救结果。

实际新增450次成功DeepSeek requests，0 failures，usage valuation¥0.080610；49,550条旧responses通过cache-index引用，replay新增API calls=0。新的450条records按ID /normalized text /title排除了此前90,100条used records。所有新inputs、source、protocol、embeddings的hash冻结；50k unique responses、840次row-level stage ledger /metrics /audit bounds、20个unrequested-label perturbation checks均通过。

主结论仍区分API cost与local monetary cost。本轮API margin=0，不能覆盖额外proxy compute；实际hardware bill和policy live API latency未测。未来若改oracle /threshold /budget，需要作为新development experiment记录，当前negative result保留。

术语：此前“AI挑选+NN”统一理解为 **simulated human curation + NN（Codex代替人挑initial100）**，不是DeepSeek selector；真实training labels仍来自DeepSeek。当前Random /NN主实验没有使用这组curated100。

完整[report /figures](experiments/rarity-query-report.md)、[verification · verification.json](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-dbpedia-rarity-10k-50k-p0001-v1.zip)、[50k逐run ledger · policy-runs.csv](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-dbpedia-rarity-10k-50k-p0001-v1.zip)已保存。

## 20. 已完成：rare-positive grid与Query-guided A/B

新增0.5% /0.2% /0.05%各10k /50k；原1% /0.1%的Random与NN原封不动引用。Query-guided补齐所有10个settings，沿用原film /hard-negative descriptions，和Random /NN共享training1000、initial100、MiniLM、LR C10、gate0.030、audit及90% precision /recall targets。没有新threshold tuning，也没有使用simulated human curated100。

以下为50k的primary gate results，每cell为5个training seeds ×20个audit draws；百分比为相对Full scan的mean API savings：

| Reference prevalence | Random | NN | Query-guided | Reference quality |
| ---: | ---: | ---: | ---: | --- |
| 1% | 72.00% | 73.05% | 67.85% | 三者均100/100达标 |
| 0.5% | 47.91% | 56.62% | 52.60% | 三者均100/100达标 |
| 0.2% | 3.57% | 10.70% | 22.13% | 三者均0/100达标 |
| 0.1% | 0% | 0% | 1.74% | 三者均0/100达标 |
| 0.05% | 0% | 0% | 0% | 三者均0/100达标 |

NN在50k /0.5%的mean precision94.11%、recall99.30%，mean API cost¥3.892417，对应Full scan¥8.972500；Random为¥4.674032，Query-guided为¥4.253051。固定policy下NN的discovery确实带来额外API savings，但local overhead仍需计价。

0.2%的Query-guided虽然mean API cost降到¥6.987795，mean precision只有85.77%；不能把22.13%的nominal savings写成quality-constrained payoff。50k的Full scan在五档prevalence中保留18个FP，而TP不断减少，precision依次96.51%、93.26%、84.62%、73.53%、58.14%。Oracle-relative audit不保证与dataset reference一致，full fallback也不保证reference targets。

10k /0.5%的Random /NN /Query-guided reference passes分别9/100、21/100、21/100，不稳定达标；1%时三者均达标，Random /Query-guided分别省29.45% /29.94%，NN省26.27%。方法ranking依赖setting，找到更多training positives不等于total cost更低。

Data构造采用nested positive与negative subsets、nested10k/50k，研究的是controlled sensitivity，不是多个独立confirmations。所有new inputs /source /protocol在新evaluation前冻结；旧1680次results hashes不变，新4620次policy provenance验证通过，共6300个policy cells。新增110条training trajectories里99个LR fits、11个one-class failures，全部保留。每cell的100次audit并非100个独立queries。

实际只补25个non-film responses，25次success、0 failures、usage valuation¥0.004492；50,450个既有responses复用。新25条records排除了此前90,550条used records，后续独立data需排除累计90,575条。Replay没有新API calls，logical costs按每个policy各自查询的unique rows计算。结果仍是API-only；local phase times单列、完整cold setup未在本轮重测、真实hardware bill未测。

下一项建议是固定其他设置的training budget1000 vs2000 A/B，检验新增training开销能否降低更大的routing /audit开销；该A/B未运行。极rare settings还需独立检查oracle-reference disagreements和baseline quality，不能仅靠增加training保证达标。跨dataset的Toxic Conversations /Jigsaw与Jev待完成。

完整[report /图 /所有表格](experiments/rare-positive-grid-ab-report.md)、[verification · verification.json](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-rare-positive-grid-ab-v1.zip)与[frozen plan](rare-positive-ab-plan.md)已保存。

## 21. 已完成：training budget1,000 vs2,000 A/B

沿用原10个DBpedia film settings（10k /50k，各1% /0.5% /0.2% /0.1% /0.05%），Random /NN /Query-guided都只把training budget增到2000。Initial100、batch10、20% exploration、MiniLM、balanced LR C10、gate0.030、DeepSeek configuration、audit与quality targets不变。Audit RNG salt保持原1000；150条新trajectories的前1000个IDs逐项等于baseline。

| Method：50k /0.5% positives | Budget1,000 API savings | Budget2,000 API savings | ΔAPI cost（2000−1000） | Reference passes |
| --- | ---: | ---: | ---: | --- |
| Random | 47.91% | 52.88% | ¥-0.446384 | 两budgets均100/100 |
| NN | 56.62% | 55.01% | ¥+0.144753 | 两budgets均100/100 |
| Query-guided | 52.60% | 56.95% | ¥-0.390528 | 两budgets均100/100 |

成本变化并不单调。50k /0.5%的Query-guided：training多花¥0.172295，routing少花¥0.567797，audit多花¥0.004974，最终净省¥0.390528；NN同setting的training多花¥0.172932、routing少花¥0.299205，但audit多花¥0.271027，最终总API cost反而增加¥0.144753。只能通过完整stage accounting判断增加training是否值得。

Quality-feasible的tested settings未扩大：1%的10k /50k、0.5%的50k在两个budgets中三种methods都100/100达标；0.5%的10k仍只有部分runs达标；0.2%及以下全部reference失败。50k /0.2%的Query-guided nominal savings从22.13%升至36.86%，mean precision却只有85.40%，不计quality-constrained payoff。Oracle-relative audit不保证修复DeepSeek自身与reference的disagreement。

每budget各150条trajectories，one-class failures从14降到2；增加training确实缓解了没有positive、无法训练LR的问题，但没有解决极rare时的最终reference quality。新增148个LR fits、2个one-class failures、6300次replay全部保留并验证。旧6300次budget1000 results未改写，合并12600个unique policy cells。每cell的100次audit是5个models各20draws，不是100个独立queries。

实际新增API calls /spending均0，全部复用50,475条既有real responses；各policy仍按unique training /routing /audit /fallback的usage计logical cost。没有新增data，后续独立pool仍需排除90,575条used records。完整cold setup和hardware bill未测，cost结论限定API-only。Default仍保留NN1000 /C10 /gate0.030作为固定study candidate，没有根据单个setting自动改成2000。

已保存[quality heatmap · quality-heatmap.png](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-training-budget-ab-v1.zip)、[API savings heatmap · api-savings-heatmap.png](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-training-budget-ab-v1.zip)、[完整report /CSV](experiments/training-budget-ab-report.md)、[verification · verification.json](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-training-budget-ab-v1.zip)与[frozen plan](training-budget-ab-plan.md)。后续跨dataset /Jev仍pending；这轮budget A/B不构成独立confirmation或普适最优budget结论。

## 22. 已完成：19档training-budget grid

**Quality 展示修订：**主图使用连续的 Precision、Recall 和 F1，直接显示实际百分比。原来的 0 /100 是满足 P、R 均 ≥90% 的 runs 数量，不是 quality 分数；pass rate 仅作辅助。例：50k /0.2% positives、Query-guided、budget 2,000 的 mean P=85.40%、R=99.00%、F1=91.70%，虽然原 pass count 为 0 /100，仍有可分析的 performance。这些是包含 audit /fallback 的 final pipeline metrics，不是 standalone LR。119,700 条 raw results、costs、原 criteria 和 best-tested-budget selection 均未改动，新增 API calls 为 0。

Budgets：100, 200, 300, 400, 500, 750, 1,000, 1,250, 1,500, 1,750, 2,000, 2,250, 2,500, 2,750, 3,000, 3,500, 4,000, 4,500, 5,000。原10k /50k与1% /0.5% /0.2% /0.1% /0.05% pools保持不变，三种samplers各形成19×5矩阵。MiniLM、balanced LR C10、gate0.030、DeepSeek、audit /targets /seeds均不变。150条canonical trajectories延长到5000；各budget只用对应prefix，1000 /2000 IDs与既有results逐项一致。

| 50k positives | Method | Best tested budget | Mean API savings | Reference P /R |
| ---: | --- | ---: | ---: | ---: |
| 1.00% | Random | 1,250 | 72.36% | 97.03% /99.48% |
| 1.00% | NN | 1,250 | 74.00% | 97.13% /99.44% |
| 1.00% | Query-guided | 2,750 | 71.73% | 96.81% /99.57% |
| 0.50% | Random | 2,750 | 57.00% | 94.04% /99.17% |
| 0.50% | NN | 1,000 | 56.62% | 94.11% /99.30% |
| 0.50% | Query-guided | 5,000（upper edge） | 62.63% | 93.81% /99.60% |

上表只在所有100个primary runs均满足reference precision /recall targets的budgets中选择最低mean API cost。50k /1%的NN best tested budget是1250，50k /0.5%的NN仍是1000，而Query-guided在本轮上界5000最低；更多training不保证cost单调下降。Upper-edge结果尚未定位更大budget的turnover；这些是development-selected observations，不能外推future optimum，也没有自动修改global default。

10k /1%的best tested budgets：Random1000、NN1250、Query-guided3000，API savings分别29.45%、29.63%、34.80%。10k /0.5%仍只有部分runs reference达标；0.2%及以下tested settings没有all-runs feasible budget。低budget可能借助full fallback获得高final quality，需联合cost /census解释。

新增2550个budget-specific training attempts中2220个LR fits、330个one-class failures全部保留。从budget3000开始，所有150个training configurations都能fit LR，但极rare时reference quality问题仍存在；不能继续把这些失败全部归因于training examples不足。

新增107100次runs与旧12600次合并为119700次。150个max-trajectory unqueried-label perturbation checks、2550个新model prefix checks、300个旧prefix matches、4200个budget100 common-initial comparisons，以及全部新runs的masks /bounds /outputs /metrics /costs验证通过。Source /inputs /embeddings /cached responses /旧results hashes不变。

新增API calls /spending均0，没有新data；各policy仍按unique training+routing+audit+fallback usage计logical API cost。Local sampler time标为cumulative-prefix estimate，audit纯函数memoization只减少重复计算，不改bounds；timings不能与旧run当作严格speedup比较。Cold setup与hardware bill未测，结论仍为API-only。后续独立data仍需排除90,575条used records。

完整[report /heatmaps /curves](experiments/training-budget-grid-report.md)、[best-tested-budget CSV](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/best-tested-budgets.csv)、[verification · verification.json](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-training-budget-grid-v1.zip)和[frozen plan](training-budget-grid-plan.md)已保存。其他datasets /Jev待完成；当前default仍保留NN1000 /C10 /gate0.030作为固定study candidate。

## 23. Standalone LR与stage cost复查

本轮补上了原final quality图无法单独回答的两件事：LR是否学得更好，以及哪个oracle-assisted stage修正了错误。所有原sampling、training IDs、DeepSeek labels、C、gate、audit和cost ledger保持原样；diagnostic refits重现已保存pool scores，不重新采样或调用API。

| 50k /1% /NN budget | LR Precision /Recall（固定20k） | Final query Precision | Mean API cost |
| ---: | ---: | ---: | ---: |
| 500 | 75.90% /93.20% | 96.79% | ¥2.7309 |
| 1,000 | 77.50% /96.00% | 97.13% | ¥2.4182 |
| 1,250 | 78.57% /96.00% | 97.13% | ¥2.3325 |
| 2,000 | 75.75% /96.80% | 97.28% | ¥2.3932 |
| 5,000 | 73.63% /98.00% | 97.10% | ¥2.6448 |

表中均5/5 fits。LR更少漏掉films，但Precision /F1未随budget单调提高。Budget1,250时routing平均修正91个LR errors并引入5.2个reference errors，随后audit平均修正0.2个、引入0.7个；没有census。主要quality改变已经发生在routing，audit主要支付certification成本。Training /routing /audit costs分别约¥0.2198 /¥0.4525 /¥1.6602。Budget到5,000时training变贵，total API cost反而上升。

50k /0.1% /NN的budget2,000→5,000均5/5 fits，固定20k evaluation的LR F1从75.42%到83.74%，但两档均98/100 runs census，final Precision约73.6%、savings约0.4%。Census可能由audit查询全部rows造成，不能只看fallback flag。

同50k /0.1% /budget2,000，Random /NN /Query-guided的LR F1分别13.99% /75.42% /81.80%，final query Precision却只有约73.53% /73.58% /74.10%。Query-guided仍有18.08% nominal API savings；这个setting不能统称“所有方法都Full scan”。它尚未满足原absolute quality targets，Full DeepSeek本身也只有73.53% Precision。保留continuous trade-off与是否达标两种信息，不将未达标的research observations删除。

固定20k evaluation包含200 positives（1%），与所有training/query pools无row ID /normalized text /title重叠，但之前已经用于development，不能算新independent confirmation。新heatmap横轴是training/query pool prevalence，所有standalone metrics的evaluation prevalence仍是1%。各stage在同一model的untrained rows上逐条对照；随着budget增加，剩余subset的positive prevalence也变化，不能把stage图跨budget的F1变化直接当LR learning curve。

Dense grid2,850个attempts中的2,504个LR models重现旧scores，346个one-class cases保留N/A；fresh10个models同样核验。独立检查用保存的coefficients重新构造20k decisions，复核57,200次stage error /cost accounting与summary分母。历史295条model records（含重复specs）、315条score-routing policies、24档threshold均已对照。原curation20k表本来就是standalone LR；原pilot的final quality来自census；threshold sweeps使用固定LR，改变的是routing /audit开销。

完整[diagnostic report](experiments/lr-stage-diagnostics-report.md)、[NN learning /final /cost图 · nn-learning-final-cost-p1pct-50k.png](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-lr-stage-diagnostics-v1.zip)、[LR F1 heatmap · standalone-lr-f1-50k.png](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-lr-stage-diagnostics-v1.zip)、[summary /有效分母](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/lr-stage-summary.csv)和[verification · verification.json](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-lr-stage-diagnostics-v1.zip)已保存。该诊断新增API支出0；没有更改global default或原targets。本节完成时使用过90,575条DBpedia records；随后新增的used records与dataset进度见Section24。

## 24. 已完成：plant与Toxic Conversations的固定配置transfer实验

本轮继续检验cost payoff，保持training budget1,000、5 paired seeds、LR C10 /balanced、gate0.030、原audit与20次audit repeats。比较Full DeepSeek、Random与NN；同时保留direct-proxy diagnostic。没有新增human curation或根据新task quality调整classifier /threshold。Full scans是真实API调用，随后用完整cache回放不同policies并按各自访问的unique rows计费。

| Task /setting | Random API savings | NN API savings | NN final Precision /Recall | 是否达到原targets |
| --- | ---: | ---: | --- | --- |
| Plant10k /1% | 36.64% | 41.67% | 100.00% /99.00% | 上表两方法各100/100 primary runs |
| Plant50k /1% | 56.91% | 68.85% | 99.80% /99.22% | 上表两方法各100/100 primary runs |
| Plant10k /0.1% | 0.00% | 0.00% | 100.00% /100.00% | 达标，但全部census |
| Plant50k /0.1% | 3.80% | 11.16% | 98.04% /100.00% | 达标；NN仍40/100 census |
| Toxic natural49,880 /7.941% | 3.46% nominal | 4.78% nominal | 17.89% /84.64% | 不达标 |

Toxic另外完成natural10k、controlled10k /40k ×1% /0.1%，共6个settings，Random /NN均不满足原reference targets。Toxic去重后train只有49,880条，controlled large采用40k，避免重复rows或借evaluation补足50k。数据来自MTEB的Civil Comments /2019 Jigsaw unintended-bias版本，不将它重复计为尚待完成的Wikipedia Jigsaw threat dataset。

Plant50k /1%的NN API cost约¥2.9345，对比Full scan¥9.4218；10k /0.1%的NN五个seeds都找到全部10个oracle positives，但当前audit checkpoints仍推进到全表。这个结果归于当前audit protocol，不能推广成所有certification都必然需要census。

Toxic的Full scan在natural49,880上的Precision17.75%、Recall85.10%，本身不达标；40k /0.1%只有40个reference positives，DeepSeek却返回13,624个yes。Training positives指oracle yes，不能当成同样多的reference positives。Row IDs、原text与labels已核验；相对oracle的audit不能保证reference-level correctness。Quality分歧的成因尚未被单独识别，不能由少量error examples断言一定是哪一方的标注错误。

两个task各有新的20k standalone LR evaluation。Plant evaluation固定1%，Toxic evaluation自然比例8.245%；这些Precision不直接当作rare query的deployment Precision。Plant40个attempts中35个fit成功，Toxic60个均可fit；5个one-class runs保留N/A与完整fallback费用。总计4,200次policies（4,000 primary），LR coefficients /scores、final outputs、audit selections与stage ledger均独立核验。

本轮得到100,330条unique query records的真实labels。已知API usage cost：Plant¥9.506066、Toxic¥8.535629，合计¥18.041695；100,347次API attempts。Plant16次HTTP失败billing unknown，另保守预留¥0.051756。Toxic1条comment为`Read below.`而触发非yes/no回答，按记录的format-repair规则加literal-comment边界retry一次；同system prompt /model /decoding，不读取reference label，两次响应与usage费用均保留。Primary task prompt没有按quality结果调参。

Cost仍是recorded-usage API口径；local runtime单列，未完成完整monetary billing或live proxy latency。所有replay costs不能相加作为实际research支出。原Windows ZIP未重打包。

报告：[跨dataset总览](cross-dataset-results.md)、[Plant详细表 /图](experiments/plant-payoff-report.md)、[Toxic详细表 /图](experiments/toxic-payoff-report.md)。后续若要称fresh confirmation，应排除已使用的DBpedia161,025条、Toxic69,880条records及normalized duplicates；汇总见[结果与exclusion metadata · cross-dataset-results-2026-12-09.json](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/project6-research-results.zip)。新tasks尚未展开19档budget grid；Jigsaw /Jev需要组员文件对齐，其他proposal缺口仍按Section4记录。
