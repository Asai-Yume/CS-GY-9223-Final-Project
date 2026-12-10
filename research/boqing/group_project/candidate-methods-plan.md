# Candidate-method comparison plan

日期：2026-12-04。状态：历史 candidate-screening draft；尚未实现或运行 experiments。

2026-12-06 更新：实验顺序、dataset scope 和主要 deliverables 以 [Cost-payoff pilot plan](payoff-pilot-plan.md) 为准。本文件保留 sampler 设计讨论；其中 Banking77、独立 discovery-first screening 和旧 experiment matrix 不再作为当前执行计划。

**本阶段要回答的问题**：在同样的 labeling budget 下，哪一种 discovery strategy 能找到有用的 positives，并训练出 quality 更好的同一个 proxy？

先比较 random sampling、cluster-bandit sampling 和 nearest-neighbor expansion。Pilot 用于检查可行性、理解 failure modes、确定后续重点；最终 method selection 以相同 quality targets 下的 end-to-end cost 为依据，需要下一阶段接入共同的 audit / fallback。Random baseline 和两个 candidates 的结果都会保留。

## 1. Candidates

| ID | Method | Selection rule | 需要验证的 trade-off |
| --- | --- | --- | --- |
| M0 | Uniform random sampling | 从 remaining unlabeled pool 中 uniform sampling without replacement | 开销最低，但 rare positives 可能一直没有被发现 |
| M1 | Cluster-bandit sampling | 根据已观察到的 oracle-positive yield，动态分配不同 clusters 的 sampling budget | 能否提高 yield，同时发现不同 positive subtypes？ |
| M2 | Nearest-neighbor expansion | 优先选择最接近已发现 oracle positives 的 unlabeled rows，同时保留 global exploration | 能否快速扩展 positives？会不会集中在一个 subtype 或放大 oracle errors？ |

**M0：统一的 baseline。** Initial sample 后，每轮继续 uniform sampling。排除已标注 rows。它与另外两个方法使用相同 proxy 和 checkpoints。

**M1：第一版采用明确、简单的 cluster-bandit adaptation。**

1. 用 query pool 的 normalized embeddings 做一次 K-means，初始设定 `K = 50`。Clustering 不使用任何 labels；同一个 pool 的 clustering 对所有 seeds 固定。
2. 每个 cluster 使用 `Beta(1, 1)` prior。已请求的 positive / negative oracle labels 分别增加该 cluster 的 success / failure counts。
3. 每轮选择 10 个 distinct rows：先从全体 remaining rows uniform 选择 2 个；另外 8 个通过 Thompson sampling 选择 cluster，再在该 cluster 的 remaining rows 内 uniform 选择。
4. 每次选择 cluster 时重新 draw scores；batch 内排除已选 rows 和 exhausted clusters。整个 batch 的 selection 使用上一轮结束时的信息，10 个 labels 返回后统一更新 posterior。
5. Initial sample 和 global-exploration rows 的 labels 也更新对应 cluster。第一版不使用 reward decay，也不在 cluster 内另加 proxy ranking。

这里的 reward 是 observed positive label，即每个 row 的 reward 为 0 或 1。它是受 [LTS](https://arxiv.org/html/2504.21211v1) 启发的 adaptation：LTS 原来的 reward 依赖 validation performance improvement，并使用不同的 model / within-cluster selection。第一版不称为完整 LTS reproduction；Beta-Bernoulli 更新在有限、不断耗尽的 pool 中作为 heuristic 使用，不用于提供 recall guarantee。

**M2：第一版采用 positive-neighbor expansion。**

1. Anchor set 只包含已经请求到、且 oracle label 为 positive 的 rows。
2. 对每个 remaining row，score 为它与任意 positive anchor 的 maximum cosine similarity。
3. 每轮先 uniform 选择 2 个 global-exploration rows，再按 similarity 选择 8 个 remaining rows。Tie 用 stable row ID 打破。
4. 如果还没有 positive anchor，整轮 10 个 rows 都采用 uniform sampling；第一轮发现 positive 后，下一轮开始 expansion。
5. 每轮结束后，用新的 positive anchors 更新 scores。第一版采用 exact similarity 和 incremental maximum scores，记录实际 runtime；需要优化时再单独评估 ANN 对 selection 的影响。

它借鉴 [SEALS](https://arxiv.org/abs/2007.00077) 和 [AnchorAL](https://aclanthology.org/2024.naacl-long.467/) 中利用 neighborhood / anchors 缩小搜索范围的思路。这是 simplified candidate，不称为这两篇论文的完整 reproduction。20% global exploration 使全表 remaining rows 保留 sampling opportunity，但不保证有限 budget 下的 subtype coverage 或 recall。

`K = 50` 和 `exploration_fraction = 0.2` 是预先指定的 pilot defaults，尚无实验依据证明最优。第一轮固定它们；如需修改，保留旧配置结果、说明原因，并在 final evaluation 前冻结。

## 2. 共同的 experimental protocol

| 项目 | 第一轮设定 |
| --- | --- |
| Embeddings | 一个 frozen sentence embedding model；所有方法共享 vectors。Implementation kickoff 时记录 model ID、revision、normalization、input truncation policy |
| Proxy | Class-weighted logistic regression，`class_weight="balanced"`，L2 regularization，固定 `C = 1`，相同 solver 和 convergence policy |
| Initial sample | 同一个 pool / predicate / seed 下，共享 100 个 uniform rows 和相同 oracle responses |
| Labeling budget | 累计 200 / 500 / 1,000；**包括 initial 100**，不是另加 100 |
| Batch size | 10；两个 adaptive candidates 每批结束后更新一次 |
| Trajectory | 每个 method / predicate / seed 跑一条到 1,000 的 trajectory，在三个 budget checkpoints 保存 snapshot |
| Seeds | 5 paired seeds：11、23、37、53、71；dataset split 和 clustering 使用另外的固定 seeds |
| Decision threshold | Pilot diagnostic 使用固定 0.5；class-weighted score 不当作已校准 probability |
| Proxy fitting | Samplers 不依赖 LR predictions，因此仅在 checkpoints fit 同配置 proxy |
| Gold access | Sampler 只能读取 text、embeddings 和已请求的 oracle labels；human gold / subtype IDs 留在 benchmark builder 和 evaluator 一侧 |

Shared initial sample 必须计费；每个 method 在 budget 200 时，只能再请求 100 个 labels。没有免费 positive seed，不因为某个 run 没有 positives 而替换 seed 或追加 budget。

如果 checkpoint 的 observed labels 只有一个 class，记录 `proxy_trainable = false`，使用该 observed class 的 constant prediction 作为明确标注的 placeholder，并继续 sampling。没有 predicted positives 时，precision 记录为 undefined；有 gold positives 而全部漏掉时，recall 为 0。失败 runs 保留在报告中。

对同一 fixed embedding model，所有方法使用一致的 text preprocessing。记录 truncation rate，避免把长文本被截断造成的 quality loss 误归因给 sampler。

## 3. 两个 pilot datasets 与 predicates

**Banking77：检查 intent discovery 和 subtype coverage。**

- [作者发布的数据](https://github.com/PolyAI-LDN/task-specific-datasets) 包含 10,003 train rows、3,080 test rows、77 intents。
- 将官方 train 做一次固定、按 intent stratified 的 80/20 split：约 8k rows 为 discovery pool，约 2k rows 为共同的 development evaluation set。这个安排比先前约 10k 的 pool 小，是为了给第一轮 method comparison 留出独立 evaluation rows。官方 test 留到配置冻结后使用。
- 初始 development predicates：`card_arrival`、`card_not_working`，以及 `card_arrival OR card_not_working OR card_acceptance`。Natural-language prompt 必须明确对应这些 intent definitions；存入 predicate manifest。
- 第一轮使用这些 pools 的实际 prevalence，记录每个 intent 的实际数量。Union predicate 的每个 intent 作为一个 known positive subtype；sampler 不可查看这些 IDs。
- 这组 predicates 改变了 prevalence、subtype count 和 predicate 内容，不能用它直接声称某一个因素的独立 causal effect。
- 后续 controlled sweep 再构造固定 N / prevalence 的可行 pools，优先 1% 和 0.5%。先检查每个 subtype 与 negatives 的可用数量，不复制 rows 来补数量，也不承诺任意 N / p / k 组合都可实现。0.1% 暂作为后续 extreme stress test。

**Jigsaw Toxic Comment Classification：检查 naturally rare filtering。**

- 使用英文 Wikipedia comments 版本。官方 train 为 159,571 rows；[TFDS](https://www.tensorflow.org/datasets/catalog/wikipedia_toxicity_subtypes) 提供清理了未评分 rows 的 63,978-row test。
- 从官方 train 用固定 seed 随机选择 50k rows 作为 discovery pool，再从剩余 train 中固定选择 20k rows 作为共同的 development evaluation set。保持自然 prevalence，不补 positives。官方 labeled test 留到 final evaluation。
- Development predicates 为 `threat` 和 `identity_hate`；TFDS 将后者命名为 `identity_attack`，implementation 必须记录 schema mapping。
- 两个 predicates 可能重叠，不把它们当作互斥 subtypes。Jigsaw 的第一轮主分析是 rare-positive discovery 和 proxy quality；subtype coverage 主分析放在 Banking77 的 union predicate。
- 固定 pool、evaluation set 和 preprocessing 后，三个 methods / 五个 sampler seeds 都使用同一批 rows。检查重复 text 和 cross-split leakage，记录清理后的实际 N、positive counts 和 prevalence。

第一轮的 development evaluation 会用于比较配置，因此其中的 quality 不能再称为 untouched final-test performance。正式报告在冻结 settings 后使用保留的 test，并增加未用于选择的 predicates；所有 methods 都报告。Final 的第三个 nuanced-predicate dataset 保留到后续阶段。

## 4. Oracle 的两步安排

**先做 gold-oracle replay，检查 candidate mechanisms。** 在 sampler 请求 label 时，oracle interface 才返回对应 human reference label，每个首次请求消耗一个模拟 labeling unit。Gold 在这里作为 perfect-oracle assumption；它不代表真实 LLM 的 quality 或 dollar cost。Independent evaluation rows 仍不可用于 training、sampler reward 或 threshold tuning。

**再接入一个固定 LLM oracle，验证 label noise 下的结果。** 沿用相同方法与 budget protocol，但重新执行由 LLM labels 驱动的 trajectories：不能沿用 gold-oracle trajectory 并只替换最后的 labels。记录 oracle ID / version、predicate prompt、decoding configuration、token usage 和实际 API spending。两种 oracle 条件分别报告，最终 method selection 不能只根据 perfect-oracle replay。

Cache key 至少包括 dataset / row-content version、predicate、model version、prompt / decoding configuration。每个 method / predicate / seed run 内首次读取一个 label 都计入 logical cost；run 内复用不重复计费。其他 run 已填充 cache，不会让本 run 的 logical cost 变成零。区分 actual research spending 与 simulated per-query cost。

## 5. Metrics、比较方式与选择规则

| 维度 | 记录什么 | 回答什么 |
| --- | --- | --- |
| Discovery | 累计 oracle positives、evaluator 计算的 human positives、positives / label request | 是找到真正有用的 samples，还是只迎合 oracle？ |
| Cold start | First-positive discovery budget、截至每个 checkpoint 的 zero-positive run count | 方法能否从没有 positives 的状态启动？ |
| Diversity | Banking77 union 的 subtype coverage、每个 subtype 的 sampled-positive count、per-subtype recall | 是否只覆盖少数 subtypes？ |
| Proxy quality | 共同 development evaluation set 上的 precision、recall、F1；同时列 TP / FP / FN 和 positive counts | 相同 budget 下，哪个 sampler 帮助 proxy 学得更好？ |
| Compute | Embedding、clustering / similarity preparation、selection、proxy fitting / inference 的实际时间 | Label savings 是否伴随较大的 local overhead？ |
| Robustness | 每个 seed 的结果、paired differences、median 与 range | 是否依赖一次幸运的 initialization？ |

First-positive budget 按可获得反馈的 batch endpoint 记录；同批 10 个 labels 同时返回时，不虚构更细的 sequential discovery latency。Banking77 的 evaluation positives 数量有限，必须同时报告 counts，不能只展示平滑的平均 recall。

**Pilot 的选择规则：**

1. 先排除实现或比较 protocol 的错误：duplicate requests、免费 seeds、gold leakage、预算不一致。修复后重跑受影响的 runs。
2. 不以 positive yield 单独决定 winner，同时查看独立 evaluation 的 precision / recall / F1、subtype coverage 和 runtime。
3. 根据多个 predicates / paired seeds 的结果确定一个主要 candidate 供深入分析；如果有明显 trade-off，则两个都保留。Pilot 不要求一定产生 winner。
4. Random baseline 与另一个 candidate 的完整结果保留；5 seeds 只支持初步观察，不凭小样本结果声称普遍优越。
5. 下一阶段给三个方法接入相同的 independent audit / fallback，预先固定 recall target、precision target 与 failure probability，再按 quality-constrained total cost 决定主方法。

Checkpoint 上的 ordinary quality estimates 不属于 certification。后续若反复审计多个 proxies / thresholds，需要专门处理 multiple testing 或使用合适的 sequential procedure，不能反复测试同一 audit set 后沿用单次 confidence claim。

在正式 cost comparison 中，单个 budget 的独立执行只承担它需要的 proxy fits；为了绘制整条 curve 额外做的 intermediate diagnostic fits 另记为 research overhead。其他真正依赖的 initialization / sampling / embeddings / audit / fallback 成本必须计入。Cached replay 的 local runtime 不能冒充 live LLM latency。

## 6. Execution order 与完成标准

| Step | 工作 | 可检查的产出 |
| --- | --- | --- |
| 1 | Data / predicate manifest，固定 splits、row IDs、gold visibility 与 embedding configuration | Pool / evaluation 不重叠；每个 predicate 的 N 和 positive counts 可复现 |
| 2 | Oracle interface + M0，先做一个 predicate 的 gold replay | 200 / 500 / 1,000 checkpoints；重复请求不扣双份 budget；gold 不泄漏到 sampler |
| 3 | M1 / M2，使用相同 initial samples 和 batch updates | 无 positives、单类 labels、exhausted clusters 的行为符合本计划 |
| 4 | 运行完整 development pilot，生成 paired comparisons | 每种 oracle condition：5 predicates × 3 methods × 5 seeds = 75 trajectories，每条三个 checkpoints，共 225 checkpoint records |
| 5 | 汇总 trade-offs，接入固定 LLM oracle 验证 | 一张 comparison table、discovery / quality curves、逐 seed 结果、主要 failure cases，以及下一阶段的 candidate recommendation |

每种 oracle condition 的 75 条 trajectories，在每条达到 B = 1,000 时最多记 75,000 个 logical training-label requests；三个 checkpoints 共用 trajectory，不把 budget 加成 1,700。若 gold replay 和真实 LLM 两种条件都完整执行，共 150 trajectories、450 checkpoint records。Gold replay 没有 LLM API spending。真实 oracle 的缓存重叠会减少实际调用，但不能据此减少各 method 的 logical query cost；audit budget 属于后续独立项。

本阶段完成的标准是：三种 candidate 都有可复现定义、可比结果和明确 failure cases，能够说明后续重点验证哪个 candidate 及其理由。TAR / BARGAIN 的 end-to-end comparisons、完整 certification 和 break-even map 进入下一阶段；当前不承诺已经证明某个方法更便宜。

**Method 来源说明。** Lightweight LR proxy 参考 [Chung et al.](https://arxiv.org/html/2603.15970v1)。M1 / M2 的来源与 adaptation 差异在上文明确列出。组合这些方法本身不构成已证实的 algorithmic novelty；本项目需要通过完整 cost / quality comparison 建立 empirical contribution。
