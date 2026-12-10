# Cross-dataset：已完成实验与组员交接

更新：2026-12-09。目的仍是检查：**换一个 task / dataset 后，小模型帮忙筛选，加上 training、DeepSeek 和 audit 的费用，最后是否还有 payoff。**

## 1. 组员 handoff

初次检查时临时附件已经失效。12 月 9 日晚从本机的持久附件目录找到了两份原文。Kai 在 handoff 中记载了 Jev 和使用 human labels 的 S2–S4 实验。本机可以独立运行这些方法；按原 row IDs 逐条重现 Kai 的数值还需要他保存的代码和底稿。[组员 handoff](project-materials/team/team-handoff.md) · [分工](project-materials/team/work-plan.md)

## 2. 已完成的实验

完整结果见 [cross-dataset results](cross-dataset-results.md)。本轮不再只是data preparation：

| Task | Query settings | 独立 standalone LR evaluation |
| --- | --- | --- |
| DBpedia plant | 10k /50k ×1% /0.1%，4组 | 20k /1% |
| Toxic Conversations | natural10k /49,880；controlled10k /40k ×1% /0.1%，6组 | 20k /自然比例8.245% |

Full DeepSeek scans是真实调用。随后用真实cache比较Random与NN，training budget固定1,000、5 paired seeds、gate0.030和原audit；没有human curator。已完成100个model attempts和4,200次policy replays。Data、standalone LR、final outputs和各stage cost均已核验。

Plant50k /1%下NN平均省68.85% API cost，且达到原P/R targets；10k /0.1%仍全部census。Toxic当前prompt /DeepSeek配置的Full scan自身未达reference quality targets，不能将其几%的nominal savings写成成功payoff。详细数字和连续quality /cost图均在报告中。

本轮新增100,330条unique query records的真实labels，已知API usage cost合计约¥18.0417；失败请求billing unknown与单条format retry单独记录。Local compute尚未完整计价，proxy replay不是实测live latency。原Windows ZIP未重打包，新文件在当前workspace。

- [Plant详细报告](experiments/plant-payoff-report.md)
- [Toxic详细报告](experiments/toxic-payoff-report.md)
- [项目同步入口](project-sync.md)

## 3. 还需要对齐或补做什么

1. **组员handoff /Jev：**原文已找回。比较同一批 rows 时，需要组员的 row IDs、predicate 和 row-level outputs。
2. **Jigsaw threat：**尚未接入。本轮Toxic来源是Civil Comments /2019 Jigsaw unintended-bias，不能重复计算为计划中的Wikipedia Jigsaw threat dataset。
3. **新tasks的budget grid：**本轮固定budget1,000做transfer check，尚未复制film的19档budget grid。
4. **Toxic的后续diagnosis：**先查当前oracle与reference的分歧。若要换prompt /oracle，应作为新configuration单独测试，保留本轮negative results。
5. **完整cost /audit验证：**Local monetary billing、live proxy latency、系统性false-acceptance /coverage checks仍待完成。

已有public Toxic数据不必再向组员索要相同raw source；优先要他实际使用的subset、IDs、labels与Jev outputs，用于比较对齐。

## 4. 最少需要组员提供什么

可直接转述给组员，尚未发送给任何人：

> 麻烦发一下你实际用于 Toxic Conversations、Jigsaw 和 Jev 的文件，优先原样导出：
>
> 1. **实际 evaluation data**：CSV / JSONL / parquet 均可，有 `row_id`、原 text、reference label；同时说明 dataset 版本、split、抽样方式，以及每个 task 问的具体问题。若不方便传 raw data，也可以给公开 source + 精确 row IDs / subset 构建脚本。
> 2. **逐条 Jev outputs**：对应 `row_id` 的 yes/no，有 score / confidence 就一起给，并说明其含义。只有汇总 Precision / Recall 表还不能接入共同的 routing / audit comparison。
> 3. **运行配置和成本记录**：model/version、prompt、threshold、异常/重试记录；已有 token usage、API cost、runtime / hardware 信息也一起给。没有记录的项标 missing 即可，不需要猜。

Jigsaw 需要明确是 `threat`、`identity_hate`、`severe_toxic` 中的哪一个（或哪些）；它们是不同 predicates。`confidence` 也需要明确是“对当前 yes/no 决策的把握”，还是 `P(yes)` / raw score；不能直接假定这些值可互换。

有原始文件就先保留原样，不要求组员为本地代码重新命名。拿到文件后可在单独的 adapter 中对齐 IDs / text hashes / labels；不同 text 或不同 predicate 的结果不能按行号硬拼。
