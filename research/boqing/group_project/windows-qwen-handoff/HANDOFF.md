# Research context and deferred Qwen workstream

最新结果：[LR /stage /cost diagnostic report](../experiments/lr-stage-diagnostics-report.md)已完成。复查当前2,860个model attempts、57,200次primary gate runs，并回查历史295条model records、315条routing policies和24档threshold。Standalone LR统一用既有20k /1% evaluation；stage corrections在每个model的同一untrained query rows上比较。Final quality确实压缩LR差异：50k /1% /NN例子的主要corrections发生在routing；更rare时audit /fallback经常接近Full scan。不能把final quality当LR分数，也不能把所有rare cases概括成零savings。新API calls /spending为0。

**以上为当前进度；下方保留历史记录。**

**Quality 展示修订：**主图使用连续的 Precision、Recall 和 F1，直接显示实际百分比。原来的 0 /100 是满足 P、R 均 ≥90% 的 runs 数量，不是 quality 分数；pass rate 仅作辅助。例：50k /0.2% positives、Query-guided、budget 2,000 的 mean P=85.40%、R=99.00%、F1=91.70%，虽然原 pass count 为 0 /100，仍有可分析的 performance。这些是包含 audit /fallback 的 final pipeline metrics，不是 standalone LR。119,700 条 raw results、costs、原 criteria 和 best-tested-budget selection 均未改动，新增 API calls 为 0。

**最新进度（2026-12-09）：19档training-budget grid已完成。** 100–500每100、500–3000每250、3000–5000每500，交叉原五档prevalence /10k与50k /三种methods。新增107100次replay、2220个fits、330个one-class failures全部验证；旧12600次results保持不变，总119700次。完整[report /heatmaps /curves](../experiments/training-budget-grid-report.md)与project-sync Section22为当前入口。

Best tested budget依赖setting：50k /1%的NN为1250（API savings74.00%）；50k /0.5%的NN仍1000，Query-guided在5000达到62.63%。5000是upper edge，不能当普适optimum。Budget3000+都能fit LR，但极rare reference quality问题仍存在。新API calls /spending均0，没有新data；default未自动切换。其他datasets /Jev及local hardware billing仍pending，Qwen继续deferred。

**以下为历史记录，当前状态以以上段落及project-sync开头为准。**

**最新进度（2026-12-08）：training budget1,000 vs2,000 A/B已完成。** 原10个settings /三种methods保持其他设置不变；新增6300次replay、148个LR fits、2个one-class failures，旧6300次results保留。更多training改善部分API cost，但未扩大所有runs满足reference targets的tested region。50k /0.5%：Random savings47.91%→52.88%，NN56.62%→55.01%，Query-guided52.60%→56.95%。完整[report与heatmaps](../experiments/training-budget-ab-report.md)及project-sync Section21为当前入口。

本轮新增API calls /spending均0，没有新data；deployment仍计入2000条training labels的usage。Default仍为NN1000 /C10 /gate0.030，没有自动全局切换2000。Quality与cost heatmaps分开呈现，低cost但reference失败的cells有标记。其他datasets /Jev和实际hardware billing仍pending；Qwen继续deferred。

**以下为此前版本的历史记录，当前状态以以上段落与project-sync.md开头为准。**

**最新进度（2026-12-08）：五档rare-positive grid与Query-guided A/B完成。** 10k /50k各覆盖1%、0.5%、0.2%、0.1%、0.05%，Random /NN /Query-guided共6300个policy cells。固定training1000 /C10 /gate0.030 /原audit：50k的1%与0.5%三种methods全部reference达标且省API cost，NN分别省73.05% /56.62%；0.2%及以下全部reference失败，部分nominal savings不算quality-constrained payoff。10k /0.5%只部分runs达标。完整[report](../experiments/rare-positive-grid-ab-report.md)与project-sync Section20为当前入口。

新增4620次replay、99个LR fits，11个one-class failures全部保留并验证；实际只补25条labels，25次success、0 failures、usage valuation¥0.004492。50,450条old responses复用，必须保留旧cache目录。各pools nested，是dependent sensitivity，不是独立confirmations。Local monetary cost、其他datasets与Jev仍pending，Qwen继续deferred；下一项budget1000 vs2000 A/B只是建议，尚未执行。

**以下为此前版本的历史记录，当前状态以以上段落和project-sync.md开头为准。**

**最新进度（2026-12-08）：0.1% rarity sensitivity已完成，结果为negative。** 固定N10k /50k、training1000、LR C10、gate0.030、原audit；只将原1% pools的90 /450条film slots替换为新non-films，其余99.1% records及位置保持。全部840次Random /NN、direct /gate policies均census，API savings=0；Full DeepSeek和final pipelines的reference precision为10k62.5% /50k73.53%，未达90% target。20条training trajectories中17个LR fits、3个one-class failures均保留。[Rarity report](../experiments/rarity-query-report.md)与project-sync Section19为最新入口。

本次只新增450个成功DeepSeek requests，无failures，usage valuation¥0.080610；49,550条旧responses通过cache-index引用，因此必须保留旧1%50k artifacts。这是dependent controlled sensitivity，不是独立fresh-data confirmation。Threshold没有因失败结果修改，其他datasets /Jev仍pending。

术语已澄清：此前“AI挑选+NN”是 **simulated human curation + NN（Codex代替人挑initial100）**，不是DeepSeek-based selector或真实human-participant study。当前Random /NN主实验未使用这组curated100。Qwen仍deferred。

**以下为此前版本的历史记录；当前状态以以上段落及project-sync.md开头为准。**

**最新进度（2026-12-08）：50k scale study已完成。** 新50k DBpedia film /1% pool排除了此前40,100条used records，另有预设nested10k control。真实Full scan成功usage为¥8.972260，50,000 requests全部成功；两个sizes共20个LR models、840次offline replay。50k上NN gate0.030平均¥2.418188、savings73.05%、reference precision97.13% /recall99.42%；Random gate省72.00%。全部runs达标，但10k control上Random比NN更省，不能写成NN普遍更优。[Scale report](../experiments/scale-query-report.md)与project-sync Section18为最新入口。Current threshold保持0.030，其他prevalence /datasets、Jev和实际local hardware billing仍pending；Qwen仍deferred。

10k control包含在50k中，不是独立replication。Cold /warm active-compute sensitivity已补充，使用假设rate，不是实际hardware账单。新的frozen inputs /responses /models /audit traces /stage ledgers /verification已包含；replay无新增API calls，避免重新调用已缓存50k labels。

**以下为此前版本的历史记录；当前结果以以上段落及project-sync.md开头为准。**

**最新进度（2026-12-08）：第一个fresh-query confirmation已完成。** 新10k DBpedia film /1% pool排除了此前30,100条records的ID /normalized text /title重复；真实Full DeepSeek scan已完成，successful usage valuation¥1.794699（失败请求billing单列unknown）。固定NN1000 /C10 /gate0.030，5个models各20次audit，mean API cost¥1.019001、savings43.22%、reference P98.04% /R100%，无full fallback；420次replay无新增API调用。[新data报告](../experiments/fresh-query-report.md)与project-sync Section17为最新入口。此处只确认1个新DBpedia query；其他N /prevalence /datasets、Jev、local monetary valuation继续pending。当前threshold保持0.030，Qwen仍deferred。

**当前已采用（2026-12-08）：NN discovery + frozen MiniLM + balanced LR C10 + training1000 + routing threshold0.030 + 原audit。** 用户已接受step0.005 sweep的最低mean API cost选择，[当前配置 · next-confirmation-candidate.json](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-dbpedia-film-10k-p001-v1.zip)已固定；[表格与曲线](../experiments/threshold-grid-report.md)保留用于report /presentation。0.01候选已归档，下面历史更新不覆盖此默认值。该candidate随后完成fresh10k与scale confirmation，详见顶部最新结果；Jev使用自己的policy。Qwen继续deferred。

日期：2026-12-07。状态：**deferred；当前不执行 Qwen implementation、fine-tuning 或 calibration fitting。**


2026-12-07 oracle decision：用户已选择 DeepSeek V4.1 Flash non-thinking，用于 Full LLM scan、training labels、audit 与 fallback；Qwen 仍为 deferred。已完成 [100-row DeepSeek engineering smoke](../experiments/smoke-report.md)，10k Full scan + Random LR / audit pilot 已运行，完整 multi-setting study 尚未完成；附带 smoke artifacts，不包含 API key。
整体 research design 与最新 milestones 以 [Project sync](../project-sync.md) 为入口；本文件只记录 Qwen deferred 的背景。

## 1. 研究目标

课程：CS-GY 9223 Data Engineering，Project 6。原 proposal：*When Do Proxy Models Pay Off? Cost and Quality of Rare-Event Semantic Filtering*。

核心问题：在满足相同 precision / recall targets 的条件下，完整计入 discovery、training、inference、quality certification 和 fallback 后，proxy 什么时候有 cost payoff？更好的 discovery 是否移动 break-even boundary？

主要 comparisons：

| Strategy | 角色 |
| --- | --- |
| Full LLM scan | 全表 reference cost 与实际 quality |
| TypeSafe Jev | Teammate 负责；现成 decision-model baseline，含独立 audit / fallback 比较 |
| Random-sample LR proxy | Query-specific proxy 的基本 baseline |
| Discovery-oriented LR proxy | 同样的 LR / audit / fallback，检验 improved discovery 的净收益 |

最新 datasets 为 DBpedia-14（film、plant）、Toxic Conversations（toxic）、Jigsaw（threat），共 12 settings。先用 gold-oracle replay 跑完整 cost / quality pipeline，再进行真实 LLM validation。具体参数、labels、audit bounds、cost ledger 和 execution order 以随包 pilot plan 为准。原 PDF 中更大的 dataset / method scope 不自动成为当前必做任务。

## 2. 为什么取消 QLoRA part

此前提出从 Qwen3.5-4B-Base 做 query-specific LoRA training：获取当前 predicate 的 labels，训练一个 classifier，再运行全表。这与现有 LR proxy 在研究角色上重叠；它主要改变了模型的 capacity、inductive bias 与 training / inference cost。

这种比较可以研究，但当前 project 已有 rare-positive discovery、audit / fallback、cost accounting 三项主要工作，再增加 adapter training、training data design 和 calibration fitting 会扩大实验范围。用户要求收紧 scope，因此取消这项任务。不得继续执行旧版 handoff 中的 LoRA hyperparameters、training budgets、adapter deliverables 或额外 500 calibration labels。

## 3. Qwen 仅作为后续可选 baseline

如果主 payoff pilot 完成后需要检验结论是否依赖 Jev，可加入一个 frozen local comparator。这个 comparison 不另起 research question，不声称复现 Jev 的 architecture 或 calibration quality。

可选边界：

- 使用官方 post-trained `Qwen/Qwen3.5-4B`，冻结 weights 和 prompt、关闭 thinking；不使用 `4B-Base` 来做本项目 training。
- 固定 predicate / row prompt，通过 yes/no candidate logits 或完整 candidate log-likelihoods 得到 normalized raw score，wrapper 输出 yes/no 与 score。验证 tokenizer boundary，不用生成的 confidence 数字替代 model score。
- 第一轮仅测量 calibration quality，不 fit calibrator。Raw score 明确标记 uncalibrated；它不等于 audit confidence bound。
- 使用相同 pool IDs、predicate definitions、quality targets；报告 standalone 与相同 independent audit / fallback 下的完整 cost。Initial query-specific training labels=0；audit oracle 仍是共同的 strong LLM，不能由 Qwen 自证。
- Quality 报 precision、recall、F1、FPR、Average Precision；calibration diagnostic 报 Brier / log loss / ECE；cost 报 local runtime、inference、audit 与 fallback。Local compute 不视为免费。
- 4-bit inference 是 memory configuration，与 QLoRA training 不同。不同 quantization 的 quality / runtime 分别记录。

参考：[Qwen post-trained model card](https://huggingface.co/Qwen/Qwen3.5-4B)、[TypeSafe models](https://docs.typesafe.ai/models)、[calibration documentation](https://scikit-learn.org/stable/modules/calibration.html)。这些链接供未来 implementation 核实；Qwen / Jev 尚未在本 workspace 运行，DeepSeek smoke results 单独记录。

## 4. Windows context 与交付状态

用户确认硬件为 NVIDIA RTX 5070 Ti 16GB VRAM、32GB RAM。Driver、Windows build、WSL 和实际 runtime 尚未检查；当前没有必要为 deferred Qwen workstream 安装 training environment。

Proposal 和研究上下文提供给 coding agent；各 model 的 input 只应包含 predicate 与 row text，不含整份 proposal 或 reference labels。原 proposal 保持原样。最新 plan 更新的是实验 scope，不是已完成的 research results。

本包包含 context 和已完成实验的可复核 artifacts。M0 的10k Full DeepSeek / Random LR / audit 链路已完成；后续工作以 project-sync.md 最新 section 为准，不重新把它当作尚未执行的任务。

2026-12-08 更新：[LR / NN diagnosis](../experiments/lr-diagnosis-report.md) 已完成，NN+C10 在当前 development pool 降低 API cost 约18%；尚待 independent confirmation / local compute valuation。Qwen 仍 deferred。

最新进度：[Curation study](../experiments/curation-study-report.md) 已完成6种 policies ×4 budgets ×5 seeds，以及新20k official-test pool 的 standalone LR evaluation。AI100 是一次冻结的模拟人工 curation；其他 training examples 由 Random / NN 补充，不是全 budget 人工精选。新20k没有付费 oracle scan / audit，不代表新的 query payoff 已确认。优先保留 NN 和 query-guided，下一步做新 query cost confirmation，再扩 N / prevalence / datasets 和 Jev。不要在已经用于比较的20k上继续调参并声称 independent evaluation。

Score-routing 更新：[报告](../experiments/confidence-routing-report.md) 与 project-sync Section13为最新进度。已有315个gate policies、500个audit-randomness runs；原proxy18%仅是原5次结果。后续candidate为NN + C10 + training1000 + gate0.01 +原audit，约38.9% API-only development savings，尚待fresh query确认。Main primary gate0.1未在原5次降低成本，必须保留。确认时排除旧10k /smoke /已用20k重复；不重新调threshold，不增加Qwen / QLoRA workstream。

0.03 follow-up更新：[追加报告](../experiments/threshold-003-report.md)与project-sync Section14为最新进度。同5个fixed NN1000 models各20次audit，0.03 mean API cost¥1.0211（43.21% API-only savings），0.01为¥1.0994、0.05为¥1.2377；新增API calls /model fits=0。0.03加入后续comparison候选，但未冻结新的confirmation方案，未启动新paid scan。原0.01 config是此前候选记录；Qwen仍deferred。

Step0.005 sweep更新：[完整报告](../experiments/threshold-grid-report.md)与project-sync Section15为最新进度。0–0.1每隔0.005，加0.2 /0.5 /1 controls，共24个thresholds ×5个fixed NN1000 models ×20次audit =2,400次cache replay。0.030最低mean API cost¥1.0211（43.21% API-only savings），0.025仅贵约¥0.0068/query；0.035开始增加audit工作量。新增API calls /model fits=0，fresh-query confirmation仍pending，未冻结新confirmation方案。Qwen继续deferred。
