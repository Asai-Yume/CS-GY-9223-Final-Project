# Rare-positive prevalence curve与discovery A/B

日期：2026-12-08。状态：本轮evaluation前固定protocol，已有1% /0.1% outcomes已知。这是controlled development extension，不是新的independent confirmation。

## 本轮要回答什么

1. 同一N与固定policy下，从1%到0.05%逐步减少positives，在哪些tested settings还能同时满足reference quality targets并节省API cost？
2. 在相同training budget、LR、routing、audit下，Query-guided相比Random /NN是否降低完整API cost，而不仅是找到更多positives？

## Matrix

| Factor | 固定或比较的值 |
| --- | --- |
| Dataset /predicate | DBpedia film，原predicate与DeepSeek non-thinking configuration |
| N | 10k /50k，small pool nested于对应large pool |
| Reference prevalence | 1%、0.5%、0.2%、0.1%、0.05% |
| Sampler | Random、NN、Query-guided |
| Training | Budget1000、initial100、batch10、20% random exploration |
| Proxy | 原frozen MiniLM embeddings，balanced LR C10 |
| Execution | Direct score0.5与routing gate0.030，两者都接相同audit |
| Audit | 原5/20/50/80/100% checkpoints，原bounds与90% /90% targets |
| Seeds | 11 /23 /37 /53 /71；每个training seed原audit draw +20 repeated draws |

已有1% /0.1%的Random /NN results直接引用，不重跑为“新结果”。新增3个prevalence ×2 sizes ×420 runs=2520；Query-guided在全部5个prevalence ×2 sizes各210 runs=2100。本轮共4620个新policy replays、110条新training trajectories；和旧1680次results一起组成6300个unique policy cells。One-class与所有failure /census保留，实际LR fit count按结果报告。

## Data与成本口径

0.5% /0.2%从既有1% pool保留固定nested positive subsets，再用已缓存non-films替换原film slots。0.05%从既有0.1% pool进一步替换5 /25条films。保持同source、negative-class mixture和绝大多数rows；新增25条non-films排除全部90,550条previously used records的ID /normalized title /text重复。Pool construction只用reference classes，不能按DeepSeek答案选容易的examples。

已查看1% /0.1%结果，因此本轮是dependent sensitivity /A/B。Cross-size与cross-prevalence有大量重叠，不能当独立queries，也不凭5个seeds声称精确确定break-even boundary。

新增DeepSeek calls预计25，工作预算¥1，其余labels按exact-request cache复用。Deployment logical cost仍逐method计training /routing /audit /fallback的unique rows及其usage，不把cache当免费。Reference quality不达标的cell不计quality-constrained payoff；另外报告oracle-relative quality与Full-scan自身的reference feasibility。

既有embeddings会按row ID复用，新增25条使用同一pinned encoder。记录vector assembly、Query-guided query scoring、sampler、fit/predict、audit的local timings；不将这些warm timings伪装成新测的full-pool cold embedding时间。Hardware monetary cost、手工query-design effort和policy live latency仍未计价，主要结论限定为API-only。

## Query-guided的公平对照

沿用原curation study的8句fixed queries、4 positive-query candidates +4 hard-negative-query candidates +2 random /batch、diversity penalty0.15。不在新prevalence上重新设计queries或调threshold。Query-specific scoring overhead单列；不是原论文完整reproduction。先比较相同gate0.030，不声称已经为所有samplers公平寻找各自最优threshold。

本轮不加入simulated human curation，也不训练Qwen。Direct vs routing已经是共同control，不另算新算法贡献。Training budget /threshold /oracle A/B作为下一阶段候选，须各自单独改变一个因素；本轮不与discovery同时改动。

## Deliverables

Prevalence×N的cost /quality table和图、Random /NN /Query-guided的paired comparison、每个stage的cost ledger、full-oracle reference quality、失败与one-class记录、原始responses引用及verification。主sync文档、current candidate evidence和Windows bundle同步更新，保留原negative results。
