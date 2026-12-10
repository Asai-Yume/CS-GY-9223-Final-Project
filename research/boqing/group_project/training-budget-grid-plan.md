# Dense training-budget grid：budget × rare positives

日期：2026-12-09。本轮grid在新增budgets的outcomes之前固定；1000 /2000 outcomes已经看过。这是controlled development extension，不能声称independent confirmation。

## Matrix与唯一变化

Budgets固定19档：100、200、300、400、500、750、1000、1250、1500、1750、2000、2250、2500、2750、3000、3500、4000、4500、5000。

初期100–500每100一个点，中间500–3000每250一个点，3000–5000每500一个点。所有预算均为实际training labels数量；heatmap的rows是categorical tested budgets，不做未测试budget的插值。

| Factor | 设置 |
| --- | --- |
| Dataset /predicate | 原DBpedia film；没有新data或prompt |
| N | 原10k /50k，各prevalence的small pool nested在large pool内 |
| Reference prevalence | 原1%、0.5%、0.2%、0.1%、0.05% |
| Samplers | Random、NN、Query-guided |
| Training | 原initial100、batch10、20% random exploration |
| Proxy /execution | 同一MiniLM embeddings、balanced LR C10、gate0.030；direct score0.5仍为control |
| Oracle /audit | 原DeepSeek non-thinking、原5/20/50/80/100% audit checkpoints与bounds |
| Targets | Reference precision /recall各90%；oracle-relative quality另列 |
| Seeds | 原11/23/37/53/71，每个model原audit draw +20 repeated draws；audit RNG salt仍1000 |

每setting /method /seed只向前生成一条到5000的canonical trajectory，其前1000与2000个IDs必须逐项等于已有results。每个budget使用对应prefix重新fit LR；没有用更大budget的labels或scores训练更小budget模型。Label callback按原batch顺序逐次揭示answers，sampler没有reference labels访问权限。Budget100时三种methods共享同一initial100，因此同seed /execution的cost与output应相同。

1000 /2000全部12600个policy runs原样复用；新增17个budgets ×10 settings ×3methods ×5seeds ×2execution ×21audit draws=107100个新runs。合计119700个policy runs，primary gate有570个summary cells，每cell为5models ×20draws=100runs。新增2550个budget-specific training attempts，实际fits与one-class failures按结果报告；只有150条延长到5000的canonical sampling trajectories，不能把所有budget prefixes当独立samples。

## Cost与执行

新增API calls /spending预期均0，50,475条已有real responses完整复用。每个policy仍按其unique training+routing+audit+remaining fallback rows的usage计logical API cost；不把cache当免费，也不重复支付prefix中的labels。旧full-scan baseline与pricing保持不变。

采样只做一次到5000，通过cumulative trace估计各prefix的local sampler time，明确标为estimate；不把读取已算好的prefix所用时间冒充deployment sampling cost。其余LR fit /predict、audit CPU time单列。Query scoring按query一次计；vectors复用，但cold embedding /hardware monetary cost未新测，主结论仍API-only。

为减少重复计算，可以对完全相同输入(N,n,x,alpha)的纯audit interval函数memoize。算法、bounds、seed、stopping条件不变；local audit timing会受memoization影响，不能与旧1000/2000 timings做speedup推断。最多两个独立pool workers并行；不改statistical protocol。

## Verification

- 冻结新protocol /evaluator /runner及所有旧source、inputs、embeddings、cache和1000/2000 results的hashes。
- 验证150条max-budget trajectories的未查询label扰动不改变selection；callback只按原顺序接收已查询labels。
- 验证所有budget models的training IDs恰为canonical prefix；核对每个prefix的positive counts、initial100以及旧1000/2000 prefix一致性。
- 独立重建107100个新runs的training /routing /audit /fallback masks、audit bounds、outputs、metrics和cost；每个run失败与census均保留。
- Budget100的三种methods在同seed下产生相同output与API cost；这作为common-initial-sample检查。

## Deliverables与选择规则

每个N单独输出quality和API savings heatmaps，三个method panels并列；横轴prevalence，纵轴19个budgets。Quality色值为reference precision /recall同时达标的observed pass rate；cost图标注quality未全部达标的cells。P /R、pre-audit recall、census /one-class、positive yield、stage costs完整存CSV。

额外汇总每个setting /method中，所有100个primary runs均达到reference targets时的最低mean API cost及其tested budget；不存在则写infeasible。这个best-on-grid是development selection，不能写成无偏future performance或普适最优budget；不自动改全局default。低budget经full fallback获得的高final quality必须结合0 savings /census解释，不能算proxy成功。

报告提供cost-vs-budget curves、selected-budget table、local timings口径、失败records和可复核artifacts。同步project-sync、cost说明与Windows bundle，保留此前A/B结论与原results；本轮不扩dataset或prevalence levels，也不调threshold。
