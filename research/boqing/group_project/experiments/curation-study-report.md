# 挑选更好的 training examples：AI 模拟人工与算法对照

命名说明（2026-12-08用户澄清）：本报告的“AI挑选”指 **simulated human curation（Codex acting as curator）**，即由Codex代替用户阅读和精选initial100 examples；不是DeepSeek-based selector，也不是真实human-participant study。主要comparison的training labels仍统一来自DeepSeek。该diagnostic没有用于之后的50k /0.1%主实验。

日期：2026-12-08。已完成；新增付费 API calls = **0**。

**主要发现：有针对性地挑 examples，明显减少了 LR 漏掉的电影；但在新 data 上，它仍把不少 non-films 当成电影。当前实验没有找到同时达到 90% precision / recall 的 standalone LR。** 在原来的 query pool 中，NN 和 query-guided 方法仍有约18% API-only savings；这个结果包含 discovery 已取得的 DeepSeek answers，以及之后的 audit，不能当作 LR 自身的准确率。

## 1. 两个问题，分开看

1. **LR 是否学得更好？** 从原有10k training pool 选 examples，训练同一 LR，再让它独立判断另一批20k records。这批新 data 没有 training answers 或 DeepSeek fallback 混入预测。
2. **筛选一次到底省不省钱？** 在原有10k query pool 上，完整计算 discovery + 原 audit / fallback 所需的 DeepSeek rows。AI 挑选与 local compute 的成本另列为未计价，不能当作免费。

这两项使用不同的 evaluation populations。新的20k没有做 DeepSeek full scan 或 audit，因此本报告**没有确认新20k query 的 cost payoff**，也不是 N=10k vs20k 的 query-scaling experiment。

## 2. AI 是怎样模拟人工挑选的

先用8句固定的任务描述做文本相似度搜索：4句描述不同 films，4句描述容易混淆的书籍、配乐、公司、人物。从原10k pool 提取60条 film-query candidates、80条 hard-negative candidates，再加40条随机 records，去重后共180条。

Codex 实际阅读了这180条完整 title / description，共8,807个 whitespace-separated words。阅读材料不包含 DeepSeek answers、dataset classes 或 reference labels，也不包含新 evaluation data。然后固定选出100条，逐条写下判断与理由：

| AI 判断的用途 | 数量 | 例子及原因 |
| --- | ---: | --- |
| 不同类型的 films | 36 | *Yeats Country* 是 documentary short；*The Great Bear* 是 animated film；*All Quiet on the Western Front (1979)* 是 television film |
| Hard negatives：与电影相关但主体不是电影 | 44 | *Stephen King Goes to the Movies* 是短篇集；*Ultimate Disney Princess* 是专辑；*Nikkatsu* 是公司；*Huang Jianxin* 是人物 |
| Ordinary negatives：普通 non-films | 20 | 地点、学校、植物、动物、建筑、交通工具等 |

选择在查看新 data 的任何预测结果之前完成。没有根据 evaluation outcome 替换 examples。这是**一位 AI curator 的一次具体挑选**，不是实际 human study，不是理想上限，也不是1000条全部手工精选。AI 已有此前 development 诊断的上下文；label-blind 指本次候选材料不显示答案，不代表与整个项目历史隔离。

主要对照统一使用这100条已有的 DeepSeek labels，以隔离“挑选方式”的作用。之后核对发现：AI 与 DeepSeek 的100条判断完全一致；与 dataset reference 有1条分歧——*The Death of Yugoslavia* 的描述是 documentary series / accompanying book，AI 和 DeepSeek 判 no，dataset 的 class 是 Film。保留分歧，不修改 reference。

另做了相同100条、改用 AI 自己 labels 的训练对照；因为 labels 完全一致，结果也一致。它没有证明换成更强的 labeling model 就能改善 LR。

可查看 100条选择及逐条理由 CSV（本地底稿）、冻结的 AI choices（本地底稿）。全部180条原始候选文字也保留在 `curator-packet.jsonl`。

## 3. 公平比较的设置

- Acquisition / training pool：原10k DBpedia train records，1% reference films，已有 DeepSeek cache。
- 新 evaluation pool：official test split 中20,000条，200 Film /19,800 other classes；固定 negative-class mixture，独立 seed。按 normalized text 或 title 排除与旧 pool、smoke 以及新 pool 内重复的 records；准备时跳过1个重复候选。
- 相同 frozen MiniLM embeddings，revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`；相同 class-weighted LR，C=10、threshold=.5。没有在新 test 上重新调这些参数。
- Cumulative DeepSeek training budgets：100 /200 /500 /1000；每组5个 paired seeds。自动方法共享 initial100，之后 batch10；100已计入 budget。
- AI variants 的 initial100 是同一个固定的 curated set；后续补充方式和 audit 使用5个 seeds。它们不是5个独立的人工作业。在 budget100，5次模型结果相同。
- 所有取得的 training answers 都保留，不能把只挑中的 positives 算费用、漏算查询后判 no 的 rows。Zero-positive / one-class runs 保留为不能训练，进入 fallback。
- 所有 sampler 仅通过 query callback 获取已选 rows 的 labels；source classes 只供事后分析。另把所有未查询 labels 翻转重放，30条 sampling trajectories 都保持不变。

| Method | 具体怎样挑 |
| --- | --- |
| Random | Uniform sampling without replacement |
| Nearest neighbor（NN） | 已找到 DeepSeek yes 后，选8条与这些 records 最相似的 +2条随机；没有 yes 则全部随机 |
| Cluster-bandit | 用 embeddings 将 texts 分50组；根据各组已查询的 yes/no 更新 Beta posterior，用 Thompson sampling 优先尝试 positive yield 较高的组；保留20%随机 |
| Query-guided | 每批4条接近 film descriptions、4条接近 hard-negative descriptions、2条随机；对与已选 examples 过于相似的候选施加固定 diversity penalty=.15 |
| AI100 + Random | AI 挑100条，然后随机补充到相同总 budget |
| AI100 + NN | 同一组 AI100，再使用 NN 补充到相同总 budget |

Cluster-bandit 和 query-guided 都是本项目的简化 candidates，不是已发表系统的完整 reproduction。Query-guided 的8句 query texts 和所有 protocol details 在训练 / evaluation 前保存到 [Plan · plan.json](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-dbpedia-film-10k-p001-v1.zip)。

## 4. 新20k data 上，LR 学得怎么样

这里 **precision** 是 LR 报出的电影中，reference 认为是电影的比例；**recall** 是200条 reference films 中被 LR 找到的比例。下表是 budget1000、5个 seeds 的 mean；不包含 training-row answers、audit 或 fallback。

| Training examples 来源 | Training 中的 DeepSeek yes 数 | Test precision | Test recall | 同时达到90% /90% |
| --- | ---: | ---: | ---: | ---: |
| Random1000 | 7–10 | 75.7% | 68.7% | 0/5 |
| NN1000 | 85–90 | 75.8% | 92.6% | 0/5 |
| Cluster-bandit1000 | 94–95 | 65.5% | 95.8% | 0/5 |
| Query-guided1000 | 95 | 76.0% | 92.0% | 0/5 |
| AI100 + Random900 | 39–42 | 71.6% | 91.3% | 0/5 |
| AI100 + NN900 | 91 | 77.0% | 94.5% | 0/5 |

AI100 本身（不再补充）的 precision=59.7%、recall=86.0%。因此“我挑了很多看起来好的 examples”没有直接得到一个可靠的 LR。加上更多 negatives / 后续 acquisition 后有所改善，但仍未达到共同 targets。

NN 的 test precision range 是75.0%–76.8%，recall92.5%–93.0%；AI100+NN 的对应范围是76.6%–77.7%、94.0%–95.0%。这些是同一 test pool 下的 seed variation，不是 population confidence intervals，也不能当作质量 certification。

预算较小时还有不能训练的 runs：Random / NN / cluster-bandit / query-guided 在100时各有1个；Random 和 cluster-bandit 在200时各有1个。所有120个 policy cells 保留，114个能训练；没有 convergence warnings。完整 [Summary CSV · summary.csv](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-dbpedia-film-10k-p001-v1.zip) 的 trainable 列标出可训练分母。另有10个已训练 runs 没有 predicted positives，precision 为 undefined；precision mean 只对有定义的 runs 计算，recall=0仍计入 recall mean。Budget1000 所有30次的 metrics 均有定义。逐项有效分母、全部整数计数与原文错误见 [详细数据](curation-detailed-results.md)，不把缺失值当好结果。

错误仍集中在 film-related non-films。例：NN、seed11、budget1000，在新20k上 TP185 /FP56 /FN15；56个 FP 包括20 WrittenWork、15 Album、9 Artist、9 Company 和3个其他类别。这支持“只追求更多 positives 不够”的判断，但不能仅凭此证明所有 LR 或 embeddings 都存在不可突破的上限。

## 5. 回到 cost payoff

下面仅是**原10k development query** 的完整流程，统一使用原 audit，precision / recall lower-bound targets 均为90%；budget1000。先前的 training answers 是该 query 已付费取得的结果，会保留在 query output 中。

| Policy | Audit pass | Mean unique DeepSeek rows | Mean API cost | API-only savings |
| --- | ---: | ---: | ---: | ---: |
| Full DeepSeek | 不适用 | 10,000 | ¥1.7981 | 0% |
| Random | 0/5 | 10,000 | ¥1.7981 | 0% |
| NN | 5/5 | 8,200.4 | ¥1.4734 | 18.06% |
| Cluster-bandit | 0/5 | 10,000 | ¥1.7981 | 0% |
| Query-guided | 5/5 | 8,201 | ¥1.4730 | 18.08% |
| AI100 + Random900 | 0/5 | 10,000 | ¥1.7981 | 0% |
| AI100 + NN900 | 5/5 | 8,201 | ¥1.4733 | 18.06% |

NN、query-guided、AI100+NN 在80% audit checkpoint 停止，保留约1800条 proxy decisions；其余 rows 使用已付费 oracle answers。它们 final reference precision / recall 均达到90%，但其中大部分质量来自 discovery / audit 已取得的 DeepSeek answers。

**Cluster-bandit 找到更多 positives，却没有更好的 payoff。** 它在500个 labels 时就找到94–95个 yes，但固定 LR 的错误仍太多，最后用完10k labels。AI100+NN 在200 /500时也能 audit pass，但都到100% census 才 pass，仍然没有 API savings。这两个结果说明，positive yield 或 audit pass 单独都不是成功标准。

三种有 savings 的 policy 只剩每次 query 约 **¥0.325** 的 API margin，可用于支付额外计算。Query-guided 与 NN 的平均 API cost 差约 ¥0.00038，没有理由据此宣布明显的 cost winner。

后续 [Score-routing study](confidence-routing-report.md) 对同一批5个 NN models各重抽20次 audit：原 NN proxy平均 savings为9.56%，而非原5次的18.06%。本表是原5次的历史 observation，不应视为稳定的期望成本；新 study 同时测试了不同 execution policy，需分开阅读。

Cost boundary：

- 本轮实际新增 DeepSeek calls=0；各 policy 的部署成本按原 cache 中历史 token usage / CNY pricing 独立计算，不能把 cache 命中记成零部署成本，也不能把所有 policies 的 logical cost 加成实际支出。
- 自动方法统一负担原10k embedding compute（此前11.01秒）。Cluster preprocessing 本次约0.32秒；query scoring 约0.003秒，另有 query embedding time；sampler、training、audit 都保留 timing。人工候选 packet 的检索时间没有单独测量，保留为未计价项。
- Query-guided selection 到1000约0.33秒，NN约0.09秒，cluster-bandit约0.03秒，均为本机 cached replay CPU timing；不是 live API latency。不同 acquisition rounds 的 API 等待未测量。Training / dev inference 与新20k research inference 的时间分字段记录，不把测试推理算成旧 query 的部署开销。
- AI curator 审阅了180条文字，而不是只付出100条的工作。该 AI inference / context、人工角色和 query design 的 overhead 没有可核实的人民币价格，不记为免费。其 API-only 列不能当作完整 monetary advantage。
- 新20k embeddings 计算约19.19秒，是本轮 research evaluation 的开销，不加入旧10k部署 query 的 ledger。

[Curation comparison · curation-comparison.png](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-dbpedia-film-10k-p001-v1.zip)

## 6. 这轮实验支撑什么，下一步做什么

支撑的结论是：**sample selection 能显著改变 discovery 和 recall，但“找到更多 positives”“LR 对新 data 可靠”“完整 query 有 payoff”是三个需要分别检查的结果。** AI 的这版 curation 不是成本更优的捷径；自动 NN / query-guided 已能达到相近的 query-level API savings。

下一步优先保留 NN 作为简单 candidate、query-guided 作为自动挑选 positive 与 hard-negative examples 的 comparator。Cluster-bandit 和 AI curation 保留为解释机制的对照，不根据这次结果扩成另一条人工标注 / 模型训练主线。

若继续改善 standalone LR，应在 development data 上研究哪些 hard negatives 没被覆盖，以及模型设置如何影响错误，再用尚未使用的数据验证；不能继续在本次20k上调参数后声称独立确认。若继续主课题，则冻结候选，在新 query pool 上跑实际 oracle / audit 与不同 N / prevalence，检查约18%的 margin 是否能覆盖 overhead。其他 datasets、Jev 与完整成本估值仍待完成。

## 7. 复核与运行

- 120个 policy cells 的 unique label ledger、final output provenance、test scores / metrics 已核对；6个 budget1000模型另行 refit，重建未查询 rows 的输出。
- 原 Random / NN 的30个对应 policies 精确复现。10,167个此前 artifacts 的 SHA-256 未变。
- 新 test 与 training 的 row IDs、normalized text 和 normalized titles 均无交集；所有 embeddings 的 row hash、shape、norm 已验证。
- 原始 plan、AI choices、sampling trajectories、所有 seeds 的结果和 row-level packed outputs / test scores 已保存；没有新 credentials 或调用 labeling API 的代码。
- 清理了其他 samplers 不需要的 NN similarity bookkeeping，并分离 research-test inference timing；重跑后全部 trajectories 与 quality / cost summaries 保持一致，见 `timing-accounting-check.json`。

入口：`curation_prepare.py` 准备新 data / label-blind packet；AI 阅读后固定 `ai-curator-choices.json`；`curation_study.py` 运行比较；`verify_curation_study.py` 复核；`curation_plot.py` 生成图表与 examples CSV。Preparations 使用已缓存的 model；source parquet 不包含在 portable bundle。

关键文件：[Results · results.json](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-dbpedia-film-10k-p001-v1.zip)、[Validation · independent-verification.json](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-dbpedia-film-10k-p001-v1.zip)、[Test error summary · test-error-summary.json](https://github.com/Asai-Yume/CS-GY-9223-Final-Project/releases/download/boqing-research-2026-12-11/study-dbpedia-film-10k-p001-v1.zip)、Evaluation provenance（本地底稿）。
