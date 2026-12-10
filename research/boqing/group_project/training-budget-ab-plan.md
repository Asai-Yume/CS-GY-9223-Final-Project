# Training budget1,000 vs2,000：固定policy A/B

日期：2026-12-08。以下protocol在2,000-budget结果之前固定。1,000-budget outcomes已经看过；本轮是controlled development A/B，不是independent confirmation。

## 问题与唯一变化

同一query的training budget从1,000增加到2,000，是否改善final reference precision /recall？额外training API cost能否被更低routing /audit /fallback cost抵消，并仍比Full scan便宜？

| Factor | 固定或比较值 |
| --- | --- |
| Dataset /predicate | 既有DBpedia film；不换rows、labels或query prompt |
| N | 既有10k /50k，nested pools |
| Reference prevalence | 1%、0.5%、0.2%、0.1%、0.05% |
| Methods | Random、NN、Query-guided |
| Training budget | 1,000（原结果复用）vs2,000（新运行） |
| Sampling | 原initial100、batch10、20% exploration；2,000的前1,000个IDs必须逐项等于原trajectory |
| Proxy | 同一frozen MiniLM、balanced LR C10、solver与max_iter保持原样 |
| Execution | Gate0.030为primary；direct score0.5保留为control |
| Audit | 原5/20/50/80/100% checkpoints、同bounds、precision /recall targets均90% |
| Seeds | 原training seeds11/23/37/53/71，每个model原audit draw +20 repeated draws |

Audit随机序列的salt固定为原1000（不是改成2000），保持相同seed convention。不同training /routing known masks导致audit population可变化；不能要求实际audit row集合相同。没有使用per-budget threshold tuning，未更换oracle或curated examples。

新增150条training trajectories，实际LR fits按结果统计，one-class failures保留。每setting3 methods ×5 seeds ×2 execution policies ×21 audit draws=630 runs；10 settings共6,300新replays，与原6,300个budget1,000 results组成12,600个cells。Primary是每method /N /prevalence /budget /execution的5 models ×20 draws=100 runs；original-five单列。

## Cost与quality口径

全部inputs /embeddings /DeepSeek responses来自已有cache，预期新增API calls与新增API spending均0。Deployment logical API cost仍按unique training +routing +audit +remaining fallback rows的真实usage计价，不能将cache当作免费的labels。2000比1000多出的training labels不能漏计，也不能把旧1000和新2000当成两段重复收费。

Quality基于dataset reference；另列oracle-relative quality和Full scan自身的reference quality。只有同时满足reference precision /recall targets才能视为quality-feasible；少花钱但quality失败不计成功。不能把Full fallback后的quality误写成standalone LR quality。

记录各stage cost、training positives、one-class /census frequency、sampler /fit /audit timings。Vectors与query descriptions复用，但local monetary cost和完整cold setup仍未测；主结论限定API-only。Budget1000的local timings来自上一轮，跨次runtime差值只作描述，不做严格speedup结论。

## Heatmaps与deliverables

每个method单独一个panel，横轴prevalence，纵轴training budget；10k与50k分行呈现。

1. Quality heatmap：颜色表示100次audit replays中reference precision与recall同时≥90%的比例；cell另标mean precision /recall。100次draws来自5个models，不是100个独立queries，不解释为population success probability。
2. API savings heatmap：颜色表示相对Full scan的mean API savings，cell标cost；未全部quality达标的cells额外标记，避免把低cost当成有效payoff。
3. Paired A/B table：按同一training seed先平均20次audit，再计算budget2000−1000的API cost和quality变化、cost components及胜出seed数。所有failures保留，不只汇报最好的seed。

冻结source /protocol /inputs /旧results hashes；检查150条trajectory的prefix一致性与unqueried-label isolation；重建6,300个新runs的masks /costs /outputs /audit bounds。保存完整report、CSV、figures与verification，并同步project-sync和Windows bundle。

只有两个budgets，不做未经测试的budget插值或最优budget声明。各sizes /prevalences /budgets共享records，是dependent comparison；本轮不扩dataset，不改默认threshold，不把失败结果覆盖掉。
