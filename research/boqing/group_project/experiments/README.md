# Initial DeepSeek smoke check

最新完成（2026-12-09）：[cross-dataset结果](../cross-dataset-results.md)。Plant4组与Toxic Conversations6组的真实Full scan、Random /NN、standalone LR、routing /audit /cost已完成并核验。新增100,330条unique query records的真实labels、100个model attempts、4,200次policy replays；已知新增API usage cost约¥18.0417。详细见[Plant](plant-payoff-report.md)、[Toxic](toxic-payoff-report.md)。Jigsaw /Jev仍待组员文件对齐；旧Windows ZIP未重打包。以下历史updates按当时状态保留。

上一轮诊断（2026-12-09）：[LR本身、stage corrections与cost诊断](lr-stage-diagnostics-report.md)完成。新增standalone LR heatmaps、learning /final quality /cost对照；复核2,860个model attempts与57,200次primary gate runs，回查历史experiments。同一既有20k /1% evaluation仅作retrospective diagnosis；该轮原19档budget results未改动，诊断本身新增API支出0。

本目录包含initial smoke及后续DBpedia pilot、confirmation、scale /prevalence /discovery comparisons和初步cross-dataset实验；以下Scope /Run先介绍最早的100-row检查。最新研究状态以[project-sync](../project-sync.md)开头为准，Jigsaw /Jev尚未完成。

Cross-dataset运行入口：`plant_experiment.py` /`toxic_experiment.py`准备固定config和embeddings，`scan_plant.py` /`scan_toxic.py`运行或resume真实扫描；完整cache存在时不再调用API。`evaluate_plant.py` /`evaluate_toxic.py`仅回放，`verify_plant_payoff.py` /`verify_toxic_payoff.py`逐条核验，`report_transfer.py plant|toxic`生成表图，`write_transfer_overview.py`生成总览。Toxic的`repair_toxic_format.py`仅处理已记录的格式异常，不能作为常规重标注脚本；细节在format-repair-policy.json。

## Scope

- Dataset：`fancyzhx/dbpedia_14` 的 train split，100 条 unique rows；10 条 Film、90 条来自其他 13 classes。
- Sampling：每个 class 的固定 slice，shuffle seed 11。这是 diagnostic convenience sample，10% positive prevalence；不是主实验的 10k / 1% pool。
- Predicate：description 的主体是否是 film。`Film` 的 zero-based class ID 为 12；reference labels 与 model inputs 分文件保存。
- Oracle：`deepseek-flash`，`thinking.type=disabled`，`temperature=0`，`max_tokens=8`；要求输出 exactly `yes` / `no`。
- 一个 request 一条 row，serial execution；共最多 100 个 unique classification requests。先执行 5 条检查，然后 resume 剩余 95 条。
- Credentials 仅从 `DEEPSEEK_API_KEY` 或 terminal 的隐藏输入读取，不保存至代码、cache 或 output。

## Run

从 course workspace 执行；仅使用 Python standard library，不需要安装 ML dependencies：

```bash
python3 group_project/experiments/deepseek_smoke.py prepare
python3 group_project/experiments/deepseek_smoke.py run --limit 5
python3 group_project/experiments/deepseek_smoke.py run
python3 group_project/experiments/deepseek_smoke.py replay
```

`prepare` 从 Hugging Face 的公开 Dataset Viewer API 获取所需 rows，保留 source responses、row IDs、content hashes 和获取前后的 Hub revision。Viewer 访问 current revision，不能声称请求本身按 commit pin；保存的 snapshots 构成这次 smoke 的固定输入。

`run` 复用已有 response cache；每次最多 100 个新 requests，设置 conservative $0.10 list-price planning stop 和 8-token output limit。该 planning stop 不是 provider billing 的硬上限。第一次 HTTP / network / parsing / usage 错误就停止，没有 automatic retries。已收到的 response 即使解析失败也保存，防止静默重复付费。

`replay` 必须全部命中已有 cache；不会获取 key 或发出 HTTP requests。它的 runtime 不能作为 live API latency。

## Artifacts

本轮固定保存到 `artifacts/deepseek-smoke-2026-12-07/`：

| File | 内容 |
| --- | --- |
| `manifest.json` / `source/` | Dataset provenance、selection、schema、source snapshots |
| `inputs.jsonl` | 只有 row ID、text、content hash；可供其他 baseline 对齐 smoke inputs |
| `reference-labels.jsonl` | Evaluator 使用的 source class 与 binary reference label |
| `oracle-config.json` | Prompt、model / decoding config、pricing snapshot；不含 key |
| `api-preflight.json` | 官方 model-list authentication check |
| `cache/` | 每条 row 的 raw response、request hash、usage、request ID、latency |
| `first-5-summary.json` | 首批 5 条 live check；其 usage 已包含在完整 100-row totals 中，不能再相加 |
| `live-summary.json` | 全部 unique responses 的 usage 与本次 invocation 新增费用，分别报告 |
| `replay-summary.json` | Offline replay 的新 API calls / incremental cost 应为 0 |
| `predictions.jsonl` | Evaluator 侧 row-level predictions、reference labels、usage 与 timing |

API prefix cache 和 local result cache 是两件事。前者按 response 的 `prompt_cache_hit_tokens` / `prompt_cache_miss_tokens` 计价；后者直接复用整条 label，无需再次请求。每条相异 text 不能因为有共同 prompt 就当成全部 cached input。

费用同时按 off-peak / peak USD list prices 计算，来源为 [DeepSeek pricing](https://api-docs.deepseek.com/quick_start/pricing/)。它是 actual token usage 对应的 list-price estimate，不是 account invoice；local compute 不包含在其中。失败请求的 billing 未确认时记 unknown。

当前用户指定的 primary budget currency 为 CNY。已完成 smoke 的 runner / raw summaries 保留原 USD fields，避免修改 cache identity；新增 `cny-cost-estimate.json` 按实际 tokens 和中国区价目重新计算。后续正式 ledger 使用 CNY，报告见 [Smoke report](smoke-report.md)。

## Interpretation

检查 data mapping、strict yes/no、non-thinking output、token accounting、cache reuse 和 response provenance。Confusion matrix 只描述这 100 条 selected examples；不能证明 90% precision / recall targets、rare-positive performance 或 cost payoff。

主实验仍需构建固定 10k / 1% pool、实现 LR / audit / fallback、完成同一 query pool 上的 cost / quality comparison。Jev 需要独立的 TypeSafe access 或 teammate row-level outputs；DeepSeek key 不用于调用 Jev。

API alias 会随时间变化。后续正式 experiments 应重新核对 model backend / price，使用新的 run configuration 和 cache namespace，保留实际 `model` / `system_fingerprint`，不能把本轮 cache 当成永不过期的 oracle。

## 10k pilot update

已运行 [10k pilot report](pilot-10k-report.md)：Full DeepSeek scan + 5 seeds × 3 budgets 的 Random LR / audit replay。`pilot_scan.py prepare` 构建 pool；`pilot_scan.py run --deadline <UTC-ISO-time>` 扫描；`proxy_pilot.py embed` 生成 fixed embeddings；`proxy_pilot.py evaluate` 使用 cache 做 LR / audit，不调用 API。

运行环境依赖见 `requirements-pilot.txt`。当前脚本同时查找 `/private/tmp/de-pilot-libs` / `/private/tmp/de-pilot-ml` 的本次临时安装；在其他机器可将这些 dependencies 安装到自己的 Python environment。仅 `prepare` 需要 `data/dbpedia-train.parquet`；该 106 MB source 不放入 portable context bundle，已保存的 pool 可直接复核 / replay。

## LR diagnostics update

[LR diagnosis report](lr-diagnosis-report.md) 给出原 Random LR 的失败分析及 NN development candidate。执行 `diagnose_lr.py` 与 `diagnose_discovery.py` 只使用已有 embeddings / oracle cache；不调用外部 labeling API。诊断结果与原 pilot artifacts 分目录保存，不覆盖原 baseline。

## AI curation / algorithm comparison update

[Curation study report](curation-study-report.md)：已完成6种 selection policies ×4 budgets ×5 seeds，以及新20k official-test pool 上的 standalone LR evaluation。AI 实际阅读180条 label-blind candidates，固定100条及其选择理由；AI variants 用 Random / NN 补充剩余 training budget。

运行入口：`curation_prepare.py`、`curation_study.py`、`verify_curation_study.py`、`curation_plot.py`。`prepare` 需要 `data/dbpedia-test.parquet`，source URL / SHA 在 evaluation manifest 中；已有 prepared artifacts 可直接运行 study / verification，不需要重新下载。模型 revision 固定，并从 local cache 加载；全部 acquisition replay 不调用付费 API。

New test precision / recall 只衡量 standalone LR；API ledger / audit 仍来自原10k query。两者不能混成新 query 的 cost-payoff confirmation。详细结果、固定 protocol、AI choices、row-level arrays 与 validation 保存于 `artifacts/dbpedia-film-10k-p001-v1/curation-study-2026-12-08/`。

`export_curation_details.py` 只读取冻结的 results / scores，输出 [详细数据说明](curation-detailed-results.md)、120次 flat CSV、budget1000的30次 CSV、每个 metric 的有效分母，以及全部 FP / FN 原文。不会重新训练或调用 API；N/A、one-class 和 no-predicted-positive cases 均显式保留。

## Score routing update

[Score-routing report](confidence-routing-report.md) 已完成：`confidence_routing.py` 运行固定 gate + 原 audit 的315个 policies；`verify_confidence_routing.py` 复核 masks / ledger / outputs，并做固定 models的500次 audit-randomness replay；`plot_confidence_routing.py` 生成图表。均不调用付费 API。

主要预设 threshold0.1 在原5次 NN1000 runs没有改善成本；探索的0.01 candidate约¥1.10，对比 Full scan¥1.80，尚待新 query确认。原 proxy的18% savings 在更多 audit draws下并不稳定，详见report。所有主质量 / cost来自旧10k，20k仅做已有scores的 gate-only diagnostic，不能当作新的 pipeline-cost confirmation。

追加入口：`compare_threshold_003.py`，见 [0.03报告](threshold-003-report.md)。不refit、不调用API；复用5个NN1000 models，新增0.03并准确复现0.01 /0.05。各100次audit的mean API cost分别为0.01 ¥1.0994、0.03 ¥1.0211、0.05 ¥1.2377。数据和stage masks独立保存在`confidence-routing-2026-12-08/threshold-003-followup/`，不覆盖原study；fresh-query confirmation仍未运行。

最新：[每隔0.005的threshold sweep](threshold-grid-report.md)。运行`sweep_threshold_005.py` → `verify_threshold_sweep.py` → `report_threshold_sweep.py`，得到24个thresholds /2,400次replay的完整CSV、stage masks、audit bounds与PNG/PDF。结果独立保存于`confidence-routing-2026-12-08/threshold-grid-0005/`；0.030最低mean cost约¥1.021，0.025约¥1.028，仍需fresh query确认。无新增API calls /model fits。

## Fresh-query confirmation

[新data report](fresh-query-report.md)已完成。新10k official-test rows与旧10k /smoke /已用20k无normalized text /title /ID重复；真实DeepSeek scan新增successful API valuation¥1.794699，420次replay无新增API。NN gate0.030 mean¥1.019001，quality targets全部满足，local compute仍未计价。

数据独立保存在`artifacts/dbpedia-film-fresh-10k-p001-v1/`，含frozen plan、input manifest、oracle cache、10个新models的training IDs /scores、逐次stage masks /costs与verification。复现入口：`fresh_query_scan.py prepare` /`embed` /`scan`，再运行`fresh_query_evaluate.py`、`verify_fresh_query.py`、`report_fresh_query.py`。已有完整cache时只需后三个步骤；不要为复现重新付费scan。其他datasets与Jev仍未运行。

## Frozen10k/50k scale study update

[Scale-query report](scale-query-report.md)已完成：新50k /1% pool + prespecified nested10k control、50k真实oracle responses、20个LR fits、840次policy replay。50k NN gate0.030省73.05% API cost，Random gate省72.00%；10k control的Random反而更省。全部完整pipeline runs达标，但不能据此认为NN普遍优于Random。

Artifacts位于 `artifacts/dbpedia-scale-10k-50k-p001-v1/`；真实responses只保存在50k/cache，10k通过row IDs复用。现有cache完整时不要重新scan；以下evaluate /verify /report命令不调用API：

```bash
python3 group_project/experiments/evaluate_scale_query.py
python3 group_project/experiments/verify_scale_query.py
python3 group_project/experiments/report_scale_query.py
```

Preparation /embedding /live scan入口为 `scale_query.py prepare/embed/scan`。`frozen-before-scan.json`校验本轮source、protocol、inputs和embeddings；用于reproduction的frozen files不要就地修改。Raw source parquet与model weights不包含在portable bundle中；利用已保存的embeddings与responses可离线复核。

Local active phase timings与hypothetical cold/warm monetary sensitivity已记录；尚未测得完整hardware bill或policy live API latency。10k control属于50k，不能当两个独立queries。其他prevalence /datasets、Jev和完整multi-setting study继续pending。

## Controlled0.1% rarity update

[0.1% report](rarity-query-report.md)已完成，artifacts位于 `artifacts/dbpedia-rarity-10k-50k-p0001-v1/`。10k /50k各保留99.1%原1% records与位置，只将90 /450个film slots换成新negatives。与1%对比依赖同一data，10k又nested在50k，不能当独立confirmations。

主结果：全部840次Random /NN、direct /gate policies均census，无API savings；Full DeepSeek reference precision也不达90%。17个LR fits与3个one-class training failures全部保留，不重新抽seed或改threshold。

Cache index引用旧1%50k的49,550条real responses，只新增450条；portable bundle必须同时保留旧1%artifacts。离线replay命令：

```bash
python3 group_project/experiments/rarity_query.py evaluate
python3 group_project/experiments/verify_rarity_query.py
python3 group_project/experiments/report_rarity_query.py
```

Preparation为 `rarity_query.py prepare/embed/freeze/scan`；已缓存完整450条时scan不会新增API调用。不要就地修改frozen files。新raw source parquet /model weights不随bundle分发；已保存embeddings足以离线复核。

## 2026-12-08：rare-positive grid与Query-guided A/B

[完整报告](rare-positive-grid-ab-report.md)汇总五档prevalence、两种N、三个samplers，gate与direct controls共6300个policy cells；旧1680次保持原样，新增4620次已验证。实际只补25条DeepSeek responses。

已保存inputs /embeddings /cache index /plans /outputs，复核不需要再调用API：

```bash
python3 group_project/experiments/verify_grid_ab.py
python3 group_project/experiments/report_grid_ab.py
```

`grid_ab.py evaluate`会跳过已有evaluation-meta的完成目录；`prepare` /`embed`是原始构建步骤，不需要为了查看结果重复执行。重新构建需要原pinned dataset与encoder，handoff不含完整source parquet或model weights。

## 2026-12-08：training budget A/B

[报告与heatmaps](training-budget-ab-report.md)对应[frozen plan](../training-budget-ab-plan.md)。已完成的budget2000 outputs在`artifacts/training-budget-ab-v1/results/`；原budget1000 outputs保留原位置。复核与重新生成报告均不调用API：

```bash
python3 group_project/experiments/verify_budget_ab.py
python3 group_project/experiments/report_budget_ab.py
```

`budget_ab.py evaluate`跳过已有evaluation-meta的完成目录。不要覆盖旧frozen inputs、models或results。

## 2026-12-09：dense training-budget grid

[报告](training-budget-grid-report.md)对应[frozen plan](../training-budget-grid-plan.md)。新增budgets的outputs在`artifacts/training-budget-grid-v1/results/`；canonical trajectories存于同root的`trajectories/`。1000 /2000引用原目录，没有复制成新结果。

```bash
python3 group_project/experiments/verify_budget_grid.py --shard 0
python3 group_project/experiments/verify_budget_grid.py --shard 1
python3 group_project/experiments/verify_budget_grid.py --combine
python3 group_project/experiments/report_budget_grid.py
```

以上均不调用API。两个verification shards可独立运行；combine需要两者完成。`budget_grid.py evaluate --shard 0/1`会跳过已有evaluation-meta的budgets，勿覆盖旧frozen data /results。完整source parquet和encoder weights仍不在bundle中，已有inputs /embeddings /cache足够复核。

## 2026-12-09：LR与pipeline分层诊断

[报告](lr-stage-diagnostics-report.md)区分固定20k上的LR-only、同model的untrained query rows上各stage corrections，以及完整query的final quality /cost。原source hashes未改变；one-class /undefined precision用N/A并保留分母。

复核入口：`python3 group_project/experiments/verify_lr_stage_diagnostics.py`。重新生成报告：`python3 group_project/experiments/report_lr_stage_diagnostics.py`。`lr_stage_diagnostics.py`可重建诊断（使用local labels，不调用API）；原sampling /audit results不覆盖。
