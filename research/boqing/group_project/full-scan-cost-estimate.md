# Full LLM scan: API cost estimate

最新实际结果（2026-12-09）：[plant /Toxic跨dataset实验](cross-dataset-results.md)新增100,330条unique query records的真实labels。Plant成功HTTP响应的已知usage cost¥9.506066；Toxic¥8.535629，包含一条格式异常及其retry，两项合计约¥18.041695。Plant16次HTTP失败billing unknown，另保守预留¥0.051756；local compute仍另列。共100,347次分类请求attempts，未将4,200次policy replay costs重复算成实际支出。使用当日核对的中国区价目；此金额仍是usage valuation而非账户invoice。

此前结果（2026-12-08）：0.1% sensitivity只新增450条labels，成功usage valuation¥0.080610，无失败请求。其余49,550条复用旧50k cache；新setting的logical Full-scan cost为10k ¥1.788534、50k ¥8.973452，所有Random /NN policies均census，没有API savings，见Section14与[rarity report](experiments/rarity-query-report.md)。以下最初预算和历史runs分别保留。

核价日期：2026-12-07。状态：本文仍是基于官方 list prices 和显式 token assumptions 的 budget estimate。随后已完成 [100-row DeepSeek smoke](experiments/smoke-report.md)：实际 17,198 input / 100 output tokens，API prefix-cache hits=0，按中国区 off-peak list price 计为 ¥0.017598。该 selected DBpedia sample 不代表三个 datasets 的完整 token distribution；不据此覆盖下文预算假设。本文范围是当前 12-setting pilot 的 oracle labels，不含新增 confirmation pools、其他 models、Jev、local compute 或税费 / retries。

## 0. 当前执行口径：CNY 与 10k pilot

用户已指定使用官方中国区人民币报价。后续 DeepSeek budget / cost ledger 的 primary currency 为 **CNY**，直接使用人民币价目，不从 USD 按汇率换算；下方 USD 表只保留为历史对照。它是 list-price valuation，实际 account invoice 未核对。

| Flash，per 1M tokens | Off-peak | Peak |
| --- | ---: | ---: |
| Uncached input | ¥1 | ¥2 |
| Cached input | ¥0.02 | ¥0.04 |
| Output | ¥4 | ¥8 |

按用户提供的纽约时间 **2026-12-06 19:44 EST**，对应北京时间 **2026-12-07 08:44**，该时点为 off-peak。纽约 12 月 6 日 20:00–23:00、12 月 7 日 01:00–05:00 对应下一个北京时间工作日的两个 peak windows。跨窗口的 run 应按实际 usage 所属时段分别估算，不能因为 off-peak 启动就整轮按 off-peak 记价。此换算使用冬令时，不能全年套用。

| 单个 10k pool、一个 predicate | 全部 off-peak | 全部 peak |
| --- | ---: | ---: |
| 按 smoke 的平均 171.98 input + 1 output tokens / row，0 prefix-cache hit | ¥1.7598 | ¥3.5196 |
| Sensitivity：500 input + 1 output tokens / row，0 prefix-cache hit | ¥5.04 | ¥10.08 |

该单-pool pilot 可先以 **¥15 DeepSeek API working budget** 作预留，覆盖较长 inputs / peak / 少量 retries 的余量；这是建议预算，不是 provider 硬 cap，也不包含 Jev / embeddings / local compute。构建完整 pool 后再用实际 token distribution 校核。固定 pool / oracle configuration 的 Full scan cache 可供其他 methods / seeds 按需 replay；研究阶段不重复为相同 label 付费，各 strategy 的 logical cost 仍独立记账。

本轮 smoke 的 raw responses、原 USD summaries 和 cache keys 保持原样；新增 [CNY valuation · cny-cost-estimate.json](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-deepseek-smoke-2026-12-07.zip) 直接按已记录 tokens 计算，不重新调用 API。[官方人民币价格与时段](https://api-docs.deepseek.com/zh-cn/quick_start/pricing/)。

## 1. Model choice 与当前官方价格

以下 USD prices 均为每 1M tokens 的官方 pay-as-you-go API list prices，不使用 Coding Plan quota、promotions 或第三方 providers。

| Model | Uncached input | Cached input | Output | Non-thinking |
| --- | --- | --- | --- | --- |
| DeepSeek V4.1 Flash，off-peak | $0.15 | $0.003 | $0.60 | 支持，需显式关闭 thinking |
| DeepSeek V4.1 Flash，peak | $0.30 | $0.006 | $1.20 | 支持 |
| GLM-5.3，Z.AI API | $1.40 | $0.26 | $4.40 | 不支持关闭，只能调整 reasoning effort |

DeepSeek 当前 API model ID 为 `deepseek-flash`，官方列出的 backend version 为 `DeepSeek-V4.1-Flash-1017`。保存实际响应 model ID、运行时间、已知 backend version、prompt / config hash；不要假设 alias 永久固定。OpenAI-compatible Chat Completions 使用 `thinking: {type: disabled}`，通过相应 SDK 的 extra body 发送。

DeepSeek 官方人民币 pricing：off-peak 的 uncached input / cached input / output 分别为 **¥1 / ¥0.02 / ¥4 per 1M tokens**；peak 全部翻倍。北京时间工作日 09:00–12:00、14:00–18:00 为 peak（中国法定节假日除外），其余为 off-peak。人民币数值直接取官方中文 pricing，不由 USD 假设汇率换算。

GLM-5.3 指旗舰 model，不是 GLM-5.3-Flash。本次没有确认 BigModel 中国区 GLM-5.3 的独立人民币价目；Z.AI USD pricing 不能代替其他 provider 的账单。GLM-5.3 不符合当前 non-thinking 要求，其实际 output usage 需要包含该 endpoint 计费的全部 tokens，不能只按最后的 yes/no 字符串估计。

来源：[DeepSeek USD pricing](https://api-docs.deepseek.com/quick_start/pricing/)、[DeepSeek CNY pricing](https://api-docs.deepseek.com/zh-cn/quick_start/pricing/)、[DeepSeek thinking control](https://api-docs.deepseek.com/guides/thinking_mode/)、[Z.AI pricing](https://docs.z.ai/guides/overview/pricing)、[GLM-5.3 feature changes](https://docs.z.ai/guides/llm/glm-5.3)。

## 2. 当前 pilot 的调用规模

| Dataset | Row-predicate evaluations，跨 settings 未去重 |
| --- | ---: |
| DBpedia：2 predicates × 2 prevalence levels × (10k + 50k) | 240,000 |
| Toxic Conversations：1 predicate × (10k + 50k) | 60,000 |
| Jigsaw：1 predicate × (10k + 50k) | 60,000 |
| 合计 | 360,000 |

这是把每个 setting 单独 full scan 的数量。Cache 相同 row / predicate / oracle configuration 的结果后，实际 unique labels 可以少于 360k；当前没有 pool manifests，不能承诺实际去重比例。不同 predicates 不能直接复用同一个 binary label。

不同 methods、training budgets、5 paired seeds 都可 replay 同一份固定 oracle-label cache，所以实际研究支出不按 180 trajectories 或 540 policy records 重复做 full scans。论文中的 strategy cost 仍按该 strategy 独立运行时实际需要读取的 labels / tokens 计算，研究缓存不使 oracle 免费。若改变 oracle / prompt / truncation / decoding configuration，重新区分 cache entries。

## 3. DeepSeek cost sensitivity

第一版按每个 request 一个 row-predicate pair，输出紧凑 yes/no，不输出 explanation。

假设每个 request 有 P=100 个稳定 shared-prefix tokens；R 为新的 row text 与所有其他 uncached overhead 的平均 tokens；O=4 个 billed output tokens。h 是 shared prefix 实际命中的比例，0–1。P、R、O 均为假设，未经过实际 tokenizer / API usage 测量。

`cost = N / 1e6 * ((R + P * (1-h)) * uncached_rate + P * h * cached_rate + O * output_rate)`

注意 h 不是整个 input 的 cache-hit ratio；R=300、P=100 时，即使 shared prefix 全部命中，整体 input cache-hit ratio 也只有 25%。

| 平均 fresh tokens R | 360k evaluations，prefix 全部命中，off-peak | 同规模，无 cache hit，off-peak |
| --- | ---: | ---: |
| 100 | ¥42.48 | ¥77.76 |
| 300 | ¥114.48 | ¥149.76 |
| 1,000 | ¥366.48 | ¥401.76 |

R=300 的单 setting：10k evaluations 约 ¥3.18–4.16；50k 约 ¥15.90–20.80。Peak 同条件翻倍。Ideal hit column 忽略少量 warm-up misses；实际通过 usage 验证。表中范围只覆盖该假设下 h 的变化，不是整个项目的保证上限。

以 R=300 的 scenario 为起点，360k labels 可暂设 **¥180** 的 off-peak working budget（无 cache hit 的 ¥149.76 加约 20% contingency），完成 token-usage pilot 后再重估。长文本、输出变长、失败 retries、额外 oracle / confirmation data 都会改变预算；不能未经测量直接视为 cap。

USD 对照：相同假设、360k evaluations、prefix 全部命中时，DeepSeek off-peak 约 $17.172；GLM-5.3 即使暂只计每行 4 个 output tokens 也约 $166.896。后者只是忽略额外 reasoning usage 的同-token-volume 对照，不是可执行的 GLM non-thinking cost estimate；两个 models 的实际 tokenizer counts 也可能不同。

## 4. 如何让 cache 真正节省开销

1. **Application result cache 优先。** Key 包括 content hash、predicate definition / prompt hash、oracle model version、decoding / truncation settings；保存 label、完整 usage、request metadata。成功结果不重复请求；invalid outputs / retries 显式计费。首次 unique row 仍需处理。
2. **API prefix cache。** 固定 system / predicate / output-format prefix，把变动 row text 放后面；同 predicate 的 requests 按 batch 调度。不要在 prefix 前放随机 ID / timestamp，不要为了命中而填充无用 tokens。
3. DeepSeek 根据已持久化的 prefix units 匹配，也会检测跨 requests 的 common prefix；cache 是 best-effort，构建需要时间，不能默认 100% hit。本次估算同时列出完全无 hit 的情况。[官方 cache rules](https://api-docs.deepseek.com/guides/kv_cache/)
4. 对第一次 full scan，独有 row text 通常按 uncached input 计费。Cache 不能将每条不同 comment 自动变成 cached input；再次遇到相同 row-predicate 时应直接用本地 result cache。
5. 优先 off-peak、non-thinking、短输出、稳定 prompt。先不把多 rows 拼成一个 LLM request；若后续尝试，单独验证 row mapping、cross-row interference、quality 与 retry cost，不假定等价。

## 5. 最小验证步骤

- 每个 predicate 抽约 100 rows，共约 400 row-predicate requests，记录真实 prompt / completion / cache-hit / cache-miss tokens、parse failures、latency。这是 token / engineering pilot，不足以证明 rare-positive recall 达标。
- 输出必须是有效 yes/no；`max_tokens` 可留出小幅格式余量，但实际按 usage 计费，不把设置的 cap 当已用 tokens。检查 disabled thinking 已生效。
- 按每个 dataset / predicate 的实际平均 tokens 重算总额；保留长文本 contribution、失败重试和 peak/off-peak 分布。完成后再决定 full scan 的执行 budget。
- 独立进行 reference-label quality evaluation。价格低并不说明 oracle 达标；Full LLM 也要接受相同 quality 检查。

该估算不更改主 research question。如果廉价 non-thinking oracle 使 Full LLM scan 已很便宜，proxy 的 setup / certification cost 可能更难摊平；这是需要测量的 break-even 条件。

## 6. 10k pilot actual usage update

已完成 10,000 successful row evaluations：1,758,081 input / 10,000 output tokens，prefix-cache hits=0；均处于 off-peak，按中国区 list prices 计 ¥1.798081。6 次 connection failures 重试成功，失败请求 billing unknown，单列约 ¥0.019002 planning allowance。15 个 Random LR / audit replay policies 无新增 API calls，logical cost 各自等于 full scan。详见 [10k report](experiments/pilot-10k-report.md)。不据此直接外推其他 datasets 的 token distribution。

## 7. Development diagnostic cost update

2026-12-08 的 LR / NN diagnostics 新增 labeling API spending=0。NN+C10 在已有 10k development pool 的5 seeds中，mean logical API cost为¥1.4733744，较 Full scan ¥1.798081 少18.06%。这是 API-only development estimate，尚未计价 local compute，也未经 independent confirmation；详见 [LR diagnosis report](experiments/lr-diagnosis-report.md)。

## 8. Curation study cost boundary

2026-12-08 已完成 [AI curation / algorithm comparison](experiments/curation-study-report.md)，仍无新增 labeling API calls。Budget1000、原10k query：NN mean¥1.4733744、query-guided¥1.4729906、AI100+NN¥1.4733280；Random、cluster-bandit、AI100+Random均¥1.798081。均沿用原 token usage / historical CNY pricing，不是新 invoice 或当前价格查询。

有 savings 的三种方案仅剩约¥0.325/query 的 API margin，尚需覆盖 local compute；AI variant 另有审阅180条、8,807 words 的 curator work，实际 AI billing / 人工时薪未测，不记零。新的20k official-test records 只用于 reference-label evaluation，未做 paid full scan / audit；其 embedding 开销是本轮 research cost，不能计入旧10k query 或用来声称新20k query 已省钱。

## 9. Score routing 与 audit randomness update

已完成 [Score-routing study](experiments/confidence-routing-report.md)，仍无新增 labeling API spending。原5个 NN1000 runs：预设gate0.1 mean¥1.4763964；探索gate0.01 mean¥1.0992346，其中training约¥0.176129、routing约¥0.224583、audit约¥0.698523，full fallback为0。对比历史Full scan¥1.798081，API margin约¥0.699；尚未扣local compute。

同5个fixed models各20个audit draws：原proxy mean¥1.6261493（savings9.56%）；gate0.1 ¥1.34243132（25.34%）；gate0.05 ¥1.23770343（31.17%）；gate0.01 ¥1.09936211（38.86%）。这些是同一development pool的cost sensitivity；此前18%仅描述原5次observations。它们不是新的live billing、独立datasets或新query确认。

所有cost仍用既有response token usage与历史CNY pricing；实际本轮API支出0，不将多个replay policies的logical costs相加成真实支出。后续真实运行须重新核对价格与模型版本，并报告local valuation和实际latency。

## 10. Threshold0.03追加结果

[0.03检查](experiments/threshold-003-report.md)复用同5个NN1000 models、各20个audit seeds：0.03 mean API valuation¥1.02108868，range¥1.015991–1.027182；相对历史Full scan¥1.798081少43.21%，API margin约¥0.777/query。相同设置下0.01为¥1.09936211、0.05为¥1.23770343。均无新增API支出；local compute未扣，不能称为end-to-end savings。此处是development sensitivity，不是新的价格报价或跨pool确认。

## 11. 每隔0.005的完整cost curve

[Threshold grid report](experiments/threshold-grid-report.md)覆盖24个thresholds，各100次固定data /models下的audit replay，共2,400次。0.030仍为最低mean API cost¥1.02108868；0.025为¥1.02790431（差¥0.00681563/query），0.020为¥1.04020651，0.035为¥1.15087828。Full scan仍按同一历史usage计¥1.798081，未重新报价。

所有threshold的training /routing /audit /fallback costs按unique rows核对；500个重叠runs复现。实际新增API支出仍为0，不能把2,400次logical cost相加成新增账单。Local compute未计价，新增figure为API-cost curve，不是已验证的end-to-end break-even curve。

## 12. 新10k query的真实scan与confirmation

2026-12-08已完成[新data验证](experiments/fresh-query-report.md)。本次新增10,000个successful oracle responses，1,754,699 input /10,000 output tokens，prefix-cache hits=0；按重新核对的中国区价目与response timestamps，全部off-peak，successful usage valuation为¥1.794699。不是invoice；7个failed attempts的billing unknown，未释放planning reservation为¥0.021168，不能当作实收费用或严格上限。

同一fresh pool的logical policy costs：Random direct¥1.794699、Random gate0.030 ¥1.297798、NN direct¥1.733228、NN gate0.030 ¥1.019001。每个policy按5个models各20次audit取mean；selected NN API savings43.22%，API margin约¥0.775698/query。420次policy replay均无新增API calls，不重复累加为真实支出。

Fresh embeddings9.76秒MPS、NN sampler0.0886秒、fit+predict0.0072秒、audit local compute0.0024秒为mean/单次phase记录；尚未计价local compute，不能称为end-to-end monetary savings。Full scan live wall time130.21秒；cache replay不支持policy live latency结论。

## 13. 新50k scale study：实际usage与logical policy cost

2026-12-08中国区off-peak：DeepSeek non-thinking处理50,000条新的DBpedia records，共8,772,260 input /50,000 output tokens，prefix-cache hits=0；50,000 requests全部成功，successful-usage valuation **¥8.972260**。128 workers的live scan约271.82秒；这不是provider invoice。

Nested10k control从该50k中预先选定，对应Full-scan usage valuation¥1.788464，没有另发10k requests。840次policy replay新增API calls=0。研究阶段实际支出只有上述一次50k scan，不能把各method /seed的logical cost相加。

| 50k policy | Mean logical API cost | API savings |
| --- | ---: | ---: |
| Full scan | ¥8.972260 | 0% |
| Random /NN direct proxy + audit | ¥8.972260 | 0% |
| Random gate0.030 + audit | ¥2.512183 | 72.00% |
| NN gate0.030 + audit | ¥2.418188 | 73.05% |

NN50k的API margin为¥6.554072/query。Measured cold active compute44.3019秒、warm0.9209秒；如果仅将已测active compute按假设¥10/hour计价，cold API+compute为¥2.541248。这只是sensitivity scenario，不是实际hardware费用；API waiting /reserved-machine等未测overhead仍需另计。

Nested10k的NN /Random API savings分别为26.27% /29.45%，因此不能把单一pool的savings外推为固定比例。[完整report](experiments/scale-query-report.md)和[50k scan ledger · full-scan-summary.json](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-dbpedia-scale-10k-50k-p001-v1.zip)保留所有依据。

## 14. 0.1% rarity experiment：只补450条labels

同日官方中国区off-peak价格下，新450条non-films的successful usage valuation为¥0.080610；450个requests全部成功，无HTTP /parse failures。49,550条exact-request旧responses复用，无需再为50k付费。Nested10k也共享相同cache；840次policy replay无新API calls。

完整50k /0.1% pool的logical Full-scan API cost为¥8.973452，nested10k为¥1.788534。Random /NN、direct /gate0.030所有policies均census，logical API cost等于对应Full scan，API savings=0。此时新增local compute没有API margin可抵消；且reference precision10k62.5% /50k73.53%本身不达标，不能把它称为quality-constrained payoff。

[Scan ledger · supplemental-scan-summary.json](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-dbpedia-rarity-10k-50k-p0001-v1.zip)保留实际新增费用；[完整report](experiments/rarity-query-report.md)区分API valuation、reference feasibility和oracle-relative audit。该费用是实际response usage对应的valuation，不是provider invoice。

## 15. 五档rare-positive grid与Query-guided A/B：只补25条labels

本轮25次新DeepSeek non-thinking requests全部成功，无HTTP /parse failures，successful usage valuation¥0.004492；50,450个同config real responses复用。新增4620次policy replay没有新增API calls，与旧1680次结果合并呈现；不能把6300个logical policy costs累加成真实支出。没有重新live scan全部十个settings。

50k /0.5%的Full-scan logical API valuation¥8.972500；Random gate¥4.674032、NN gate¥3.892417、Query-guided gate¥4.253051，分别省47.91%、56.62%、52.60%，均满足reference targets。50k /0.2%的Query-guided虽mean¥6.987795、省22.13%，但reference precision85.77%，不计quality-constrained payoff。

本轮重新记录sampler、LR、audit和Query-guided scoring时间，reuse embeddings不代表deployment embedding免费；没有新的全pool cold timing或实际hardware monetary bill。主表仍为API-only。费用依据历史response usage和已保存的中国区pricing，不是新报价或invoice。[完整report](experiments/rare-positive-grid-ab-report.md)与[新增25条usage ledger · supplemental-scan-summary.json](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-rare-positive-grid-ab-v1.zip)保存详细数据。

## 16. Training budget A/B：新增API支出0

Budget2000的6300次replay全部命中既有cache，无新provider requests或data。Deployment logical cost仍完整计入2000条training labels，不把cache记作免费；与budget1000比较时不重复支付其前1000条。

50k /0.5%的Query-guided从¥4.253051降到¥3.862523，净省¥0.390528；NN从¥3.892417升到¥4.037170，多花¥0.144753。两者两个budgets均满足reference targets，说明更多training不保证更低total API cost。Full scan依旧¥8.972500，以上仍是历史usage valuation，非新账单。

Local timings单列、未测hardware monetary bill或新cold setup；budget1000 runtime来自旧run，不作严格speedup结论。[完整report](experiments/training-budget-ab-report.md)给出stage deltas和API savings heatmap，并标记quality不合格的低cost cells。

## 17. Dense budget grid：新增API支出0

新增107100次policy replay均复用既有50,475条real responses，没有新provider requests。每个budget仍按其unique training /routing /audit /fallback的usage计logical API cost；与旧12600次结果合并不是新增账单。定价仍来自既有response usage valuation，非新报价或invoice。

19档budget揭示额外payoff：50k /1%的NN best tested budget1250，API savings74.00%；50k /0.5%的Query-guided在5000达到62.63%，优于原2000的56.95%。这些cells均reference达标，但5000为grid上界，future optimum未知。其他极rare cells即使nominal savings增加，reference质量仍不可行。

图表仍为API-only；sampler prefix time estimates与memoized audit CPU timings分别标注，不作为跨轮speedup证据。完整cold setup /hardware bill未测。[完整report](experiments/training-budget-grid-report.md)提供每档stage accounting和quality标记。

## 18. LR /stage复查：新增API支出0

本次只读取旧cache与results、重建LR并做local evaluation，未发出provider requests。报告中的cost仍是原query按unique training /routing /audit /fallback rows计的historical API valuation，不是新增账单。Research refit /20k evaluation成本不混入deployment ledger；完整local billing仍未计价。见[LR /stage /cost report](experiments/lr-stage-diagnostics-report.md)。
