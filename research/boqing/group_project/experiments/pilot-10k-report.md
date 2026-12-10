# 10k DBpedia film pilot results

日期：2026-12-07。已完成 fixed 10k / 1% pool 的 Full DeepSeek scan，以及 Random LR + audit / fallback 的 15 个 cached-oracle replay policies。还没有运行其他 datasets、discovery methods、Jev 或 final confirmation。

## Main result

**下表的 precision / recall 是 final pipeline outputs，不是 LR 自身的 quality。** 15 个 policies 都 fallback，最终输出来源都是 Full DeepSeek labels，因此与 Full scan metrics 完全一致。应同时阅读后面的 pre-audit comparison；不能据此写成“LR 与 DeepSeek 一样准确”。

| Strategy | Runs | Audit pass | Fallback | Final precision | Final recall | Logical API cost / policy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full DeepSeek | 1 | N/A | N/A | 97.03% | 98.00% | ¥1.798081 |
| Random LR, budget 200 | 5 | 0/5 | 5/5 | 97.03% | 98.00% | ¥1.798081 |
| Random LR, budget 500 | 5 | 0/5 | 5/5 | 97.03% | 98.00% | ¥1.798081 |
| Random LR, budget 1000 | 5 | 0/5 | 5/5 | 97.03% | 98.00% | ¥1.798081 |

当前 fixed configuration 下，15 个 Random LR policies 全部 fallback，unique oracle labels 都回到 10,000，API savings=0；还发生了 embeddings / training / audit 的 local overhead。这支持“该 setting 下该 Random LR configuration 没有 payoff”的初步结论，不证明所有 proxies 或 discovery methods 都不划算。

### 为什么 final metrics 一样？

以 seed=11、training budget=1,000 为例：

| Output stage | Precision | Recall | Output 来源 |
| --- | ---: | ---: | --- |
| Random LR pipeline，audit 前 | 75.65% | 87.00% | 1,000 条 training rows 使用已付费 oracle labels；其余 rows 使用 LR predictions |
| Audit 未通过，执行 full fallback 后 | 97.03% | 98.00% | 全部 rows 使用 DeepSeek labels |
| Full DeepSeek baseline | 97.03% | 98.00% | 同一份完整 DeepSeek labels |

这不是两个模型独立预测后恰巧得到一样的数字。Fallback 的定义就是使用 oracle 结果；本轮所有 policies 的 final labels 因此与 Full DeepSeek labels 相同。

**实际 full scan 确实做过：**本次固定 10k pool 中每条 row 都有真实 DeepSeek response，总共 10,000 个成功 request IDs，另有 6 次 connection failures 后重试。它不是整个 560k-row DBpedia train split，也不是三个 datasets 的完整 experiment matrix。后续 15 个 proxy runs 采用 cached-oracle replay，实际新增 API calls=0；各 policy 的 logical cost 仍按其独立执行所需 labels 计算。

还有一个会影响下一步 protocol review 的细节：14 个可训练 runs 的 audit 一直推进到 100% census，training + audit 已经覆盖 10k rows，所以标记 fallback 时无需再获取 labels；剩下 1 个 run 没有 training positives，直接用 fallback 获取 remaining 9,800 labels。也就是说，14 个 runs 的 label budget 在 audit 阶段已耗尽。这同时反映当前 proxy quality 与该保守 audit schedule，需要在后续分析中区分，不能只看 final metrics。

更新后的 [Comparison CSV · comparison.csv](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-dbpedia-film-10k-p001-v1.zip) 同时记录 pre-audit / final metrics、output source、audit labels 和 fallback remaining labels；具体核查见 [Fallback explanation · fallback-explanation.json](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-dbpedia-film-10k-p001-v1.zip)。

## Data / oracle

- DBpedia train split；10,000 unique rows，100 Film / 9,900 other entities。按 class seeded random permutation sampling，固定 negative-class mixture，排除先前 100-row smoke examples / duplicate text。Dataset seed=20261207；reference labels 不进入 model inputs。
- `deepseek-flash`、non-thinking、temperature=0、max_tokens=8、one row per request、64 concurrent workers。先检查 5 条后完成全表。
- Full scan API wall time=78.27 seconds。10,000 successful responses、6 connection failures followed by retries、0 parse failures；没有 missing rows。失败请求没有取得 response usage，是否扣费未知，未伪装成 zero cost。
- 实际 successful usage：1,758,081 input、10,000 output；prefix-cache hit tokens=0。成功请求按官方中国区 off-peak list prices 计 ¥1.798081；另对失败请求保留约 ¥0.019002 的 conservative planning allowance，非 invoice / 保证上限。全部 successful response timestamps 属于 off-peak。
- Reference confusion matrix：TP=98、FP=3、TN=9897、FN=2；precision=97.03%、recall=98.00%、F1=97.51%。这是该 development pool 的 observed quality，不是 universal quality guarantee。

## Proxy / audit

- Frozen embeddings：`sentence-transformers/all-MiniLM-L6-v2`，revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`；attention-mask mean pooling、L2 normalization、256-token truncation、384 dimensions。Device=mps，本轮 embedding compute=11.01 seconds；含 model loading 的耗时=13.11 seconds。
- Class-weighted LR，C=1、L2、threshold=.5、lbfgs。Seeds=11/23/37/53/71，累计 training budgets=200/500/1000，包含 initial100；同 seed 的 budgets 使用同一 uniform trajectory。Budget 200 有 1/5 run 没有 oracle positives，按计划直接 fallback。
- Audit：frozen outputs 后在 predicted-positive / predicted-negative strata 分别 uniform without replacement；5%/20%/50%/80%/100% checkpoints。Finite-population hypergeometric intervals，10 个 two-sided intervals 各 failure=.005，total delta=.05；precision / recall lower bounds 均 >=.90 才 pass。
- Interval inversion 已与 small-population enumeration 对照检查。Oracle labels 只通过 training / audit 所选 row IDs 使用；reference labels 只用于 evaluation。每个 checkpoint policy 独立记账，audit labels 不进入后续 training-budget trajectory。
- Random LR 的 pre-audit quality 未达到共同 targets。Budget 1000 时，5 个 seeds 的 precision 约 68.2%–75.7%，recall 58%–90%；所以本轮失败不能只归因于 audit 过于保守。
- 本地 replay 没有新增 DeepSeek API calls。15 个 policies 的 logical cost 各自独立计算，不能把它们相加成实际研究支出，也不能因为命中 research cache 就给每个 policy 记零。

## Cost interpretation / limits

API cost 使用 [中国区官方 CNY list prices](https://api-docs.deepseek.com/zh-cn/quick_start/pricing/)，未核对 account invoice。Local compute 已计时，尚未赋予 CNY rate；目前没有完整 monetary total-cost comparison。API savings=0 加额外 runtime 已足以说明这组 policies 没有显示 savings，但不能据此定量声称完整系统贵多少。

本轮没有改 prompt / threshold 来追求 reference metrics，没有使用 official test split。Cross-split duplicate check、其他 datasets / prevalence、discovery candidates、Jev、confirmation 和 local-compute sensitivity 尚待完成。

## Artifacts

- [Comparison CSV · comparison.csv](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-dbpedia-film-10k-p001-v1.zip)
- [Full scan summary · full-scan-summary.json](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-dbpedia-film-10k-p001-v1.zip)
- [Random LR policies · random-lr-results.json](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-dbpedia-film-10k-p001-v1.zip)
- Pool manifest（本地底稿）
- [Artifact verification · artifact-verification.json](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-dbpedia-film-10k-p001-v1.zip)

Raw responses、request IDs、usage、errors、row hashes、model revision、seeds 与 charged row IDs 均已保存。Credential-pattern scan 未发现 key 写入 experiment files。
