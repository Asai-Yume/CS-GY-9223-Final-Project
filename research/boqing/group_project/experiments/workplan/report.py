"""Publish the local narrative only after J5, paired replays and evidence checks have finished."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from prepare import OUT,EXP
from datasets import INTENTS

def pct(x):return f'{x:.1%}'
def money(x):return f'¥{x:.2f}'
def table(head,body):
    return '\n'.join(['| '+' | '.join(head)+' |','| '+' | '.join(['---']*len(head))+' |']+['| '+' | '.join(map(str,r))+' |' for r in body])
def group_desc(s):
    if s.startswith('controlled/'):
        _,task,p=s.split('/');return task+' · '+f'{float(p):.2%}'+' human prevalence'
    return s.replace('new/','J5 / ')
def publish():
    verdict=json.loads((OUT/'verification.json').read_text());assert verdict['complete']
    summary=json.loads((OUT/'paid-summary.json').read_text());assert summary['complete']
    ledger=pd.read_csv(OUT/'new-cost-ledger.csv');scan=pd.read_csv(OUT/'fullscan-human-quality.csv')
    response_coverage=pd.read_csv(OUT/'primary-response-sensitivity.csv')
    methods=pd.read_csv(OUT/'method-comparison.csv');front=pd.read_csv(OUT/'break-even-frontier.csv')
    relative=pd.read_csv(OUT/'same-quality-frontier.csv')
    h1=pd.read_csv(OUT/'H1-held-out.csv').set_index('predictor');h2=pd.read_csv(OUT/'H2-official-test.csv')
    scale=pd.read_csv(OUT/'H3-scale.csv');extra=pd.read_csv(OUT/'H3-routing-tar.csv')
    floor=pd.read_csv(OUT/'finite-audit-floor.csv')
    votes=pd.read_csv(OUT/'toxic-vote-bands.csv');j4=pd.read_csv(OUT/'J4c-acceptance.csv')
    coverage=pd.read_csv(OUT/'certificate-coverage.csv')
    ablation=pd.read_csv(OUT/'lean-audit-ablation.csv')
    filmab=ablation[ablation.setting=='new/film'].groupby(['rule','schedule']).standard_api_saving.mean()
    bank=pd.read_csv(OUT/'banking-holdout-deepseek.csv');humanbank=pd.read_csv(OUT/'banking-holdout-human.csv')
    ds=methods[methods.oracle=='deepseek'];real=front[(front.oracle=='deepseek')&(front.price_schedule=='fixed_off_peak')&(front.cny_per_hour==5)&front.cold]
    def metric(setting,method,budget=None):
        ss=ds[(ds.setting==setting)&(ds.method==method)]
        if budget is not None:ss=ss[ss.budget==budget]
        assert len(ss)==1,(setting,method,budget,len(ss))
        return ss.iloc[0]
    def winner(setting,rule):
        return real[(real.setting==setting)&(real.rule==rule)].iloc[0]
    def wtext(r):
        if pd.isna(r.winner):return '无方法达标'
        return f'{r.winner} · {money(r.mean_total_cny)} · {pct(r.saving)}'
    def H(rate,m):
        return h2[(h2.prevalence==rate)&(h2.budget==1000)&(h2.method==m)].iloc[0]
    def S(n,m):
        return scale[(scale.n==n)&(scale.method==m)&(scale.prevalence==.001)&(scale.budget==1000)].iloc[0]
    def E(n,m):return extra[(extra.n==n)&(extra.method==m)&(extra.prevalence==.001)].iloc[0]
    def bankmean(b):return bank[bank.training==b].f1.mean()
    # Re-read the actual binary macro F1 for each natural toxic policy.
    toxicrows=pd.concat([pd.read_csv(p) for p in (OUT/'replays-v2').glob('new_toxic-deepseek-*.csv')])
    sm=toxicrows[toxicrows.method=='S2'].groupby('budget').raw_lr_macro_f1.mean()
    natural=scan.set_index('task');costs=ledger.set_index('task');fresh=natural.loc['toxic'];threat=natural.loc['threat']
    by_class=pd.read_csv(OUT/'dbpedia-fullscan-by-class.csv')
    organism=by_class[by_class.task=='organism']
    people=organism[organism.source_class.isin(['artist','athlete','office holder'])]
    overlap=json.loads((OUT/'film-prompt-overlap.json').read_text())
    scan_table=table(['J5 filter','Rows','Human matches','Precision','Recall','统一单价 API','回执实付'],[
        [k,f'{int(natural.loc[k,"n"]):,}',f'{int(natural.loc[k,"gold_positive"]):,}',pct(natural.loc[k,"precision"]),pct(natural.loc[k,"recall"]),money(costs.loc[k,'standard_offpeak_cny']),money(costs.loc[k,'known_cny'])] for k in ['film','organism','toxic','threat',*INTENTS]])
    examples=['film1/10k','film01/10k','film1/50k','new/film','controlled/film/0.001','new/organism','controlled/organism/0.001','new/threat','controlled/threat/0.001','new/toxic']
    breaktable=table(['Table','Full scan P / R','Full API','Human P/R ≥ .90','Human Recall ≥ .90 + oracle certificate'],[
      [group_desc(s),f'{pct(metric(s,"S1").final_precision)} / {pct(metric(s,"S1").final_recall)}',money(metric(s,'S1').full_api_cny),wtext(winner(s,'human P/R')),wtext(winner(s,'human recall + oracle recall certificate'))] for s in examples])
    pay=[]
    for s in ['film1/10k','film01/10k','film1/50k','new/toxic']:
        for method in ('S6-original','S6-lean','TAR-heuristic','TAR-target'):
            r=metric(s,method);pay.append([group_desc(s),method,pct(r.final_precision),pct(r.final_recall),f'{r.labels:,.0f}',pct(r.api_saving)])
    pt=table(['Table','Strategy','Human P','Human R','Mean paid rows','API saving'],pay)
    first=metric('film1/10k','S6-original');rare=metric('film01/10k','S6-original');big=metric('film1/50k','S6-original')
    zero=votes[(votes.prompt=='J5')&(votes.band=='0')].iloc[0]
    ambiguous=votes[(votes.prompt=='J5')&votes.band.isin(['[.25,.5)','[.5,.75)'])]
    h1p=h1.loc['prevalence','auc_success'];h1s=h1.loc['sample-only','auc_success']
    audit500=S(500000,'S4');ideal=floor[(floor.n==500000)&(floor.prevalence==.001)].iloc[0]
    filmnow=metric('new/film','S6-lean'); filmfull=metric('new/film','S1')
    same_size=[]
    for prevalence in (.001,.005,.01,.05,.1):
        setting=f'controlled/film/{prevalence:g}'
        base=metric(setting,'S1');route=metric(setting,'S6-lean')
        same_size.append([pct(prevalence),pct(base.final_precision),pct(route.final_precision),pct(route.final_recall),pct(route.api_saving),f'{round(route.joint*route.replays)}/{int(route.replays)}'])
    prevalence_table=table(['100k film · prevalence','Full Precision','NN Precision','NN Recall','NN API savings','NN 达到 90/90 的次数'],same_size)
    matched_quality=[]
    for setting in ['new/film','controlled/film/0.001','new/organism','new/threat','new/toxic']:
        v=relative[(relative.setting==setting)&(relative.oracle=='deepseek')&(relative.price_schedule=='fixed_off_peak')&(relative.tolerance_pp==1)].iloc[0]
        matched_quality.append([group_desc(setting),f'{pct(v.full_precision)} / {pct(v.full_recall)}',v.method+(f' ({int(v.budget)})' if v.budget else ''),f'{pct(v.precision)} / {pct(v.recall)}',f'{money(v.total_cny)} / {money(v.full_cny)}',pct(v.saving)])
    relative_table=table(['Table','Full P / R','Method (training budget)','Method P / R','Method / Full cost','Saving'],matched_quality)
    report=f"""# Project 6 · 什么时候值得少调用 DeepSeek？

这轮新做的 150,000 行 film 表提供了一个直接的对照。按同一套 token 单价，让 DeepSeek 每行都看，API 费用是 **{money(filmfull.api_cny)}**，human Precision / Recall 为 **{pct(filmfull.final_precision)} / {pct(filmfull.final_recall)}**。用 NN routing 加 lean audit，5 个 seeds 平均只需查 **{filmnow.labels:,.0f} 行**，API 费用 **{money(filmnow.api_cny)}**，Precision / Recall 为 **{pct(filmnow.final_precision)} / {pct(filmnow.final_recall)}**。有些无关的记录容易被 DeepSeek 误报，小模型先排除这些记录后，最终 Precision 反而更高。

这 **{filmnow.labels:,.0f}** 行里，先用 **{filmnow.training_labels:,.0f}** 行训练 LR，再请 DeepSeek 判断 **{filmnow.routing_labels:,.0f}** 行可能的电影，随后随机抽查 **{filmnow.audit_labels:,.0f}** 行被排除的记录。这五次都通过了抽查。和 Full scan 相比，平均每次少了 **{filmfull.final_fp-filmnow.final_fp:,.0f}** 个误报，多漏掉 **{filmnow.final_fn-filmfull.final_fn:,.0f}** 部电影，API 省 **{pct(filmnow.api_saving)}**。此处只计调用费，下面的 break-even 表另计本地 compute。

## 成本统一按 tokens 计算

所有方法都按同一套人民币单价重算。每百万 tokens，主表采用 `input cache hit` ¥0.02、`input cache miss` ¥1、`output` ¥4。每次比较都将方法实际用到的行逐条相加，`input tokens = hit + miss`。以 film Full scan 为例，{filmfull.input_cache_hit_tokens:,.0f} 个 hit、{filmfull.input_cache_miss_tokens:,.0f} 个 miss、{filmfull.output_tokens:,.0f} 个 output 按统一单价折成 **¥{filmfull.api_cny:.5f}**，调用时段的回执合计 **¥{filmfull.receipt_time_api_cny:.5f}**。本机复用一份已保存的回答无需再次调用 API；这里的 cache hit 专指 DeepSeek 回执里的 prompt cache hit。[官方中国区单价](https://api-docs.deepseek.com/zh-cn/quick_start/pricing/) · [固定价格与计算口径](artifacts/workplan-no-jev-v1/token-price-model.json)

另将所有方法同时按固定高峰价 ¥0.04 / ¥2 / ¥8 每百万 tokens 重算。纯 API cost 同时翻倍，纯 API savings 比例相同。加入本地 compute 后，两种时段各自重新选出达到质量要求的最低总成本方法。首轮 221,988 条有 usage 的历史回执逐条核对后均为空闲价，所以首轮原报告中的 API 费用已经符合主表标准。无真实 LLM 回执的受控实验报告 labels 数量和比例。[逐策略 token 用量与两套费用](artifacts/workplan-no-jev-v1/token-payoff.csv) · [两种统一价格下的 break-even](artifacts/workplan-no-jev-v1/break-even-frontier.csv)

在原来的 DBpedia film 实验里，10k 行、1% 电影时，S6 平均省了 **{pct(first.api_saving)}** 的 API 费，human Precision / Recall 为 **{pct(first.final_precision)} / {pct(first.final_recall)}**。同样 10k 行降到 0.1%，S6 的 API savings 为 **{pct(rare.api_saving)}**。把 1% 的表扩到 50k 行，S6 平均省 **{pct(big.api_saving)}**。一个便宜的方法还得答得足够好，才算研究里的 payoff。

## 把表固定为 100,000 行，电影越少会怎样？

下面都用本轮同一条 film prompt、同一个 1,000-label NN 方法和同一套 audit。每个占比抽 5 张表，每张表换 5 个 sampler seeds。电影越来越少时，即使只错报少数 non-films，也容易淹没真正的电影。表中同时给出统一价格下的 API savings 和达到两个质量要求的次数。

{prevalence_table}

首轮的 film prompt 明确举出了导演、书、原声专辑等反例，新一轮的统一 prompt 只问主体是否为电影。两轮有 **{overlap['n']:,}** 条文字完全相同的 records。在这批记录的 **{overlap['positive']}** 部电影中，两次都找到了 **{overlap['j5']['tp']}** 部；两次的误报分别是 **{overlap['historical']['fp']}** 和 **{overlap['j5']['fp']}**。两个 Full scan 使用同一模型配置，调用日期不同。因此表的规模或 prevalence 不能单独解释跨轮差异。[同一批 records 的答案和两版 prompt 对照](artifacts/workplan-no-jev-v1/film-prompt-overlap.json)

## 到底跑了什么

- 对每一个 filter，先让 DeepSeek Flash non-thinking 判断整张表，再用同一份逐条答案重放其他方法。每个方法只为它自己要看的 rows 付费。最后用独立的 dataset human labels 算 Precision 和 Recall。
- J5 完成 **{summary['valid']:,}** 个不同的 row/filter 判断。9,000 个 pilot 回答直接复用。本机本轮回执实付 **{money(summary['known_cny'])}**，同一批 tokens 按统一空闲价为 **{money(summary['standard_offpeak_cny'])}**。另有 **{int(ledger.unknown_usage.sum())}** 次请求缺少 usage，保守预留 **{money(ledger.unknown_cny_reserve.sum())}**。首轮本机回执为 ¥41.08。两轮只计本机任务的独立 DeepSeek response ID；组员另跑的请求不计入这份账。多种策略可以重放同一份回答，因此各策略的模拟费用不能相加当作实际支出。[两轮费用明细](artifacts/workplan-no-jev-v1/combined-cost-ledger.csv)
- 对照包含 Full scan、Random LR、带 audit 的 Random LR、S4 discovery、Hybrid、你的 NN routing、lean audit，以及两种 TAR stopping rules。原始表用 5 个 sampler seeds。新作的 rare tables 每个条件用 5 个 table seeds × 5 个 sampler seeds。受控 H1–H3 的 seeds、训练预算和全量来源见 [DECISIONS](../project-materials/team/DECISIONS.md)。

读表时，**S2 / S3** 都是随机挑例子训练 LR，S3 多一步抽查。**S4** 先去可能有匹配记录的地方找训练例子。**S6** 把可能匹配的记录送给 DeepSeek，并抽查被排除的记录；`S6-random-lean` 用随机训练例子，`S6-lean` 用 NN 找例子。**TAR** 按相关程度分批核查，达到停止条件就交付已找到的匹配记录。`TAR-heuristic` 看到连续三批没有匹配就停；`TAR-target` 用独立抽样设定停止条件，可以给出相对于 DeepSeek 的 Recall certificate。

## 哪些任务能交付

左边的标准要求每次运行在人类参考答案上 Precision 和 Recall 都达到 90%。右边是 TAR 的目标，只要求 human Recall 达到 90%，并额外要求该方法有对 oracle Recall 的 95% certificate，或已查遍全表。表里是达标方法中平均 total cost 最低的一个。金额包含按 ¥5/小时计的本地运行时间以及一次 cold embedding；最后一个数字是相对 Full scan 的节省比例。

{breaktable}

Full scan 也可能达不到 human target。表中的“无方法达标”覆盖全部实测方法和 seeds。实验后在同一批表上挑出的最低费用描述的是已观察到的条件，部署到新任务时仍需独立验证。[所有 setting、方法、预算和 compute 单价](artifacts/workplan-no-jev-v1/break-even-frontier.csv)

如果实际要求是保住 Full scan 当前的质量，还能省多少钱？下面要求在**每一次**配对测试中，Precision 和 Recall 各自最多比当次 Full scan 低 **1 个百分点**。表里列出符合要求的方法中平均总成本最低的一个，仍含本地 compute。对本身表现较弱的 filter，这个问题衡量能否便宜地复现现有质量。误报是否可以接受，可直接看表中的 Precision。[允许差 0、1、2、5 个百分点的所有比较](artifacts/workplan-no-jev-v1/same-quality-frontier.csv)

{relative_table}

![按 human matches 数比较总成本](artifacts/workplan-no-jev-v1/figures/cost-by-matches.png)

## Discovery 和 audit 分别做了什么

1. **挑训练例子。** 在 10k 行的受控表上训练，再用另外 56k 条官方 test records 检查 LR 本身。0.1% prevalence、1,000 个 training labels 时，Random 和 S4 的平均 held-out Recall 为 **{pct(H(.001,'Random').recall)} 和 {pct(H(.001,'Discovery').recall)}**。20% 时是 **{pct(H(.2,'Random').recall)} 和 {pct(H(.2,'Discovery').recall)}**。这是 7 种 filter 定义的平均。另用 14k 条独立 rows 设计 close/far subtypes。[Held-out LR](artifacts/workplan-no-jev-v1/H2-official-test.csv)
2. **看训练集能否预警。** 每次留下整个 predicate 做验证。仅用 prevalence 预测 LR 能否达到 90% Recall，AUC 为 **{h1p:.3f}**。用实际找到的 positives 数和它们附近的已标注样本组成，AUC 为 **{h1s:.3f}**。[H1 结果](artifacts/workplan-no-jev-v1/H1-held-out.csv)
3. **证明已经找够。** 在 500k 行、0.1% film 的理想设定中，若已经找到 500 个 positives，并且抽查没碰到漏掉的电影，一次性随机 audit 至少需要 **{int(ideal.min_zero_hit_audit):,}** 行，占全表 **{pct(ideal.fraction_table)}**。实际 S4 在 1,000 个训练例子后、audit 前的平均 Recall 是 **{pct(audit500.pre_recall)}**，最后平均付费检查了 **{pct(audit500.label_fraction)}** 的表。这个 5% 左右的数字适用于指定的单次抽查设定。[理想 audit](artifacts/workplan-no-jev-v1/finite-audit-floor.csv) · [实测 S2–S4](artifacts/workplan-no-jev-v1/H3-scale.csv) · [同表 S6/TAR](artifacts/workplan-no-jev-v1/H3-routing-tar.csv)

![Training budget、prevalence 和 LR Recall](artifacts/workplan-no-jev-v1/figures/controlled-film-heatmap.png)

图里只看 film。左边是 LR 在当前 10k 行表上的 Recall，中间是在 56k 条从未参与选例和训练的记录上测出的 Recall。右边是方法省掉的付费行数，即使当次质量很差也照实显示。三列使用相同的 table seeds 和 sampler seeds。

首轮还把 training budget 从 100 到 5,000 分成 19 档，在 10k 和 50k film 表上比较 Random、NN 与 Query-guided。对应的 LR 分数、DeepSeek 介入前后的质量和 cost curves 可以并排看。[19 档 training budget 与成本](training-budget-grid-report.md) · [LR、routing 和 fallback 各阶段的结果](lr-stage-diagnostics-report.md)

## 同一批数据上，每个选择花了多少

S6-original 是你的原始 NN 方法，先找训练例子，把可能匹配的行交给 DeepSeek，再抽查剩下的行。S6-lean 改了抽查规则。TAR-heuristic 连续三批没找到 positive 即可停止；TAR-target 另取独立 random sample 找 29 个 targets，直到 review 找齐它们。此表是五个 seeds 的均值，API savings 暂未扣本地 compute。

{pt}

每个 seed 的 standalone LR、audit 前后质量、training / routing / audit / fallback 费用都能单独查看。TAR 的 random target 样本和后续 review 也分别计费。[各方法明细](artifacts/workplan-no-jev-v1/method-comparison.csv) · [逐次 replay](artifacts/workplan-no-jev-v1/replays-v2/)

为了分清哪项改动起作用，另做了一个四组对照。固定 film 150k 的 training rows、routing 和抽查顺序，只换 certificate 公式或检查时间点。沿用原来的比例时间点时，旧公式和 lean 公式分别省 **{pct(filmab['historical','fractional'])} / {pct(filmab['lean','fractional'])}**。换用固定条数时间点时，分别省 **{pct(filmab['historical','absolute'])} / {pct(filmab['lean','absolute'])}**。[相同抽查顺序的 ablation](artifacts/workplan-no-jev-v1/lean-audit-ablation.csv)

## 新 Full scan 与 public research 对照

{scan_table}

原 prompt 在 **{summary['valid']-summary['secondary_labels']:,} / {summary['valid']:,}** 个 row/filter 上直接得到 yes/no。其余 **{summary['secondary_labels']}** 个保留了最初的 abstention 或失败记录，再用同一 DeepSeek 模型补查。对非二元回答，补查只强调按眼前文字给出 yes/no，保留原 filter。补查费用 **¥{response_coverage.resolution_cny.sum():.5f}** 已计入总额。另按所有未答记录分别作最有利和最不利判断，给出原 prompt 的 Precision / Recall 范围。[各 filter 的原始覆盖率、质量范围和补查成本](artifacts/workplan-no-jev-v1/primary-response-sensitivity.csv)

DBpedia organism 的原始问题写的是 “The primary entity is a living organism.” 我们用 DBpedia 的 animal 和 plant 两类作 reference positives。从 artist、athlete、office holder 三类看，DeepSeek 对 **{int(people.deepseek_yes.sum()):,} / {int(people.rows.sum()):,}** 条描述人的记录回答 yes；这些回答在该 reference 下都算 false positive，占 organism 全部 false positives 的 **{pct(people.fp.sum()/max(organism.fp.sum(),1))}**。所以这个任务的结果同时反映了英文问题的含义和 dataset 分类的口径。[逐类 confusion counts](artifacts/workplan-no-jev-v1/dbpedia-fullscan-by-class.csv)

在 Toxic 的 {int(fresh.n):,} 条评论上，完整 J5 prompt 的 Precision / Recall 是 **{pct(fresh.precision)} / {pct(fresh.recall)}**。48,998 条可唯一匹配到 Civil Comments 原始投票，882 条有多条原始匹配。落在 25% 至 75% 投票区间的评论贡献 **{pct(ambiguous.share_all_matched_errors.sum())}** 的已匹配 errors。即使没有人投 toxic，仍有 **{int(zero.errors):,}** 条被模型报为 toxic。一次 human vote share 只能说明标注者之间的分歧；这里无法识别错误的因果来源。[逐投票分组与 A/B/J5](artifacts/workplan-no-jev-v1/toxic-vote-bands.csv)

Banking77 的五个指定 intents 在官方 held-out test 上，200 / 1,000 个 DeepSeek training labels 的 mean positive-class F1 为 **{bankmean(200):.3f} / {bankmean(1000):.3f}**，Full DeepSeek 为 **{bank.full_positive_f1.mean():.3f}**。Chung 等在 Table 5 报告 77 个 intents 的 Proxy / LLM macro F1 为 0.700 / 0.707，使用 Gemini 和不同 prompt。Toxic 自然表上，同一条 yes/no query 的两类 binary macro F1 为 **{sm[200]:.3f} / {sm[1000]:.3f}**（Random LR，在 200 / 1,000 预算下），Full J5 为 **{fresh.macro_f1:.3f}**。跨模型、跨 filter 或跨抽样的数字仅作 setup 对照。[Banking77 逐 intent](artifacts/workplan-no-jev-v1/banking-holdout-deepseek.csv) · [Chung 等，Table 5](https://arxiv.org/html/2603.15970v1#S5.T5)

官方 Banking77 test 的 3,080 条中有 6 条文字也出现在 train。去掉这 6 条后，1,000-label proxy / Full DeepSeek 的 mean positive-class F1 为 **{bank[bank.training==1000].text_disjoint_proxy_f1.mean():.3f} / {bank.text_disjoint_full_f1.mean():.3f}**。

## 可复现范围

本机用冻结的 MiniLM 实现了整套对照。原始 S6 的 5 个 film 10k runs 与首轮底稿在四个 confusion counts、付费行数和 API cost 上逐一吻合。Kai 在 handoff 里还记载了 Jev 和 human-label S2–S4，本轮未运行 Jev。核对他的原版结果或在他的 private repo 提 PR，仍需要他的代码、原版 150k row IDs、EmbeddingGemma vectors 与 J4 tables。API 费用按回执和中国区价目计算，机器费用是单价情景，结论适用于这里的 predicates、模型和 tables。[核验清单](artifacts/workplan-no-jev-v1/verification.json) · [历史费用与证据](workplan/B1.md) · [J4c 核对](workplan/J4c-local.md)
"""
    (EXP/'workplan-results.md').write_text(report)
    boundrow=j4[j4.scope=='10k to 500k size sweep'].set_index('method')
    j4text=f"""# J4c · independently checkable local results

Kai's handoff identifies four errors in the original J4 report. His tables and source code are absent locally. The figures below use the independently frozen MiniLM experiment.

1. A false reject is a rejected output whose Recall would already meet 0.90 immediately before fallback, including corrections from the purchased audit sample. A false accept is the reverse. At training budget 1,000, S3 rejected {int(boundrow.loc['S3','false_reject'])} of {int(boundrow.loc['S3','good'])} qualifying outputs. S2 accepted {int(boundrow.loc['S2','false_accept'])} of {int(boundrow.loc['S2','bad'])} failing outputs. A certificate at the census can deliver zero savings. [Decision counts and denominators](../artifacts/workplan-no-jev-v1/J4c-acceptance.csv)
2. On the natural 49,880-comment table alone, the reconstructed random proxy's binary macro F1 is {sm[200]:.3f} at 200 labels and {sm[1000]:.3f} at 1,000, using J5 labels. These figures do not verify Kai's approximate 0.74 on his different natural table. [Full-scan agreement](../artifacts/workplan-no-jev-v1/fullscan-human-quality.csv)
3. At each discovery checkpoint, some matching rows have already been found. The residual denominator includes only remaining matches. The reconstructed output credits the found rows before evaluating recall. Runs with no remaining true positives are counted separately. [Discovery versus residual pool](../artifacts/workplan-no-jev-v1/J4c-discovery-vs-residual.csv)
4. The direction of the score is explicit. Using the same score to predict success versus failure reverses the AUC, with half credit for ties. A one-class bin has undefined AUC. [AUC in both directions](../artifacts/workplan-no-jev-v1/J4c-auc-direction.csv)

In {int(coverage.trials.sum()):,} simulated without-replacement audits across {len(coverage)} fixed populations, the largest empirical false-certification rate was {pct(coverage.false_rate.max())}. Its largest per-scenario one-sided 95% upper bound was {pct(coverage.one_sided_95_upper.max())}. This is a stress test of these populations, separate from the stated confidence construction. [Coverage by scenario](../artifacts/workplan-no-jev-v1/certificate-coverage.csv)
"""
    (EXP/'workplan/J4c-local.md').write_text(j4text)
    paper=f"""# When does a query-specific proxy pay for rare semantic filtering?

## Abstract

We study the end-to-end cost of rare semantic filtering under two operational goals: human-reference precision and recall of at least 0.90, and recall-oriented review at 0.90. We measure full-scan quality and separately account for the cost of discovery, verification, audit and fallback. A shared DeepSeek Flash non-thinking cache covers {summary['valid']:,} new row–predicate pairs. On a historical 10k film query, an audited nearest-neighbor routing policy saved {pct(first.api_saving)} of API cost at 1% prevalence and {pct(rare.api_saving)} at 0.1%. In a controlled 500k table at 0.1%, an ideal zero-hit audit could use {pct(ideal.fraction_table)} of the table, yet a 1,000-label discovery policy still used {pct(audit500.label_fraction)} in end-to-end execution.

## Research question and related work

Under a fixed quality requirement, when do the LLM calls avoided by a proxy pay for gathering training examples, checking uncertain rows, certifying recall and recovering from failure? Chung et al. evaluate lightweight proxies for semantic queries, including random training samples and in-sample checks. BARGAIN develops adaptive sampling for LLM cascades under quality constraints. Lewis, Yang and Frieder derive statistical stopping rules for technology-assisted review. Our empirical comparison puts learned filters and review on the same row-level cost basis, and scores the final output against human references in addition to the oracle used for certification. [Chung et al.](https://arxiv.org/abs/2603.15970) · [Zeighami et al.](https://arxiv.org/abs/2509.02896) · [Lewis et al.](https://arxiv.org/abs/2108.12746)

## Design

We freeze public DBpedia-14, Toxic Conversations, Jigsaw and Banking77 inputs, a MiniLM encoder and a balanced logistic regression. Controlled table construction spans one, three, five or seven source classes, close or far in embedding space, and eight prevalence levels from 0.1% to 20%. We reserve 14k official-test rows to define class groups and 56k further rows to measure standalone generalization. Shared real-label replays use five sampler seeds. Rare query cells are additionally repeated on five independently constructed tables drawn without replacement within each table. Controlled scale tests range from 10k to 500k rows, with shared table and sampler seeds across methods.

The historical routing policy buys 1,000 training labels, verifies every remaining row with estimated probability at least 0.030, then audits the rejects. The lean variant uses a single exact one-sided upper bound for missed positives with per-look error spending. The certified TAR comparison stops when all 29 independently sampled relevant targets have been encountered by a blinded review. Only the union of purchased rows is charged. We compare cold embeddings and warm reuse at four hourly rates. We reprice observed cache-hit input, cache-miss input and output tokens at common rates of ¥0.02, ¥1 and ¥4 per million tokens. The peak sensitivity doubles the three API rates while holding compute charges fixed. Receipt-time spend remains in a separate ledger. [Protocol and experimental decisions](../project-materials/team/DECISIONS.md) · [Provider rate card](https://api-docs.deepseek.com/zh-cn/quick_start/pricing/)

The initial frozen request yielded binary labels for {summary['valid']-summary['secondary_labels']:,} of {summary['valid']:,} row–predicate pairs. We retained the primary failures and resolved {summary['secondary_labels']} rows separately with the same model. We include their cumulative cost and compute best- and worst-case primary-prompt precision and recall on each table. [Primary response coverage](artifacts/workplan-no-jev-v1/primary-response-sensitivity.csv)

## Results

- **Predicting proxy quality.** Under leave-one-predicate-out evaluation, the AUC for a prevalence-only success predictor was {h1p:.3f}. The predictor using the observed positive count and within-sample neighbor purity achieved {h1s:.3f}.
- **Finding examples and predicting unseen rows.** At 0.1% prevalence, standalone held-out recall at training budget 1,000 averaged {pct(H(.001,'Discovery').recall)} under discovery and {pct(H(.001,'Random').recall)} under random sampling. At 20% the corresponding recalls were {pct(H(.2,'Discovery').recall)} and {pct(H(.2,'Random').recall)}. Retrieving positives from the query table and learning a transferable decision boundary are different end points.
- **Certifying recall.** With 500 confirmed matches, an optimistic single-look zero-hit audit in a 500k table requires {int(ideal.min_zero_hit_audit):,} rejected rows. S4's pre-audit recall in that table averaged {pct(audit500.pre_recall)}. The complete system's label cost reached {pct(audit500.label_fraction)} of a census. On these same tables, S6-lean and target TAR used {pct(E(500000,'S6-lean').fraction)} and {pct(E(500000,'TAR-target').fraction)} of all rows, respectively.
- **Labeler mismatch.** On natural Toxic Conversations, full J5 DeepSeek filtering yielded {pct(fresh.precision)} precision and {pct(fresh.recall)} recall. On Jigsaw threat they were {pct(threat.precision)} and {pct(threat.recall)}. Proxy agreement with the oracle therefore measures a different quantity from human-reference quality.
- **Measured payoff on the 150k film query.** The full oracle cost {money(filmfull.api_cny)} at {pct(filmfull.final_precision)} precision and {pct(filmfull.final_recall)} recall. NN routing with the lean audit used {filmnow.labels:,.0f} rows on average, costing {money(filmnow.api_cny)} at {pct(filmnow.final_precision)} precision and {pct(filmnow.final_recall)} recall.
- **Effect of rarity at fixed size.** In 100k-row film queries, NN routing with the lean audit saved {pct(metric('controlled/film/0.001','S6-lean').api_saving)} at 0.1% prevalence and {pct(metric('controlled/film/0.1','S6-lean').api_saving)} at 10%. In a separate paired comparison on {overlap['n']:,} identical film records from the historical and current scans, both prompts retrieved {overlap['j5']['tp']} true positives. The detailed historical prompt returned {overlap['historical']['fp']} false positives and the shorter current prompt returned {overlap['j5']['fp']}. The scan dates also differed.
- **Chung comparison.** Across five frozen Banking77 intents, held-out mean positive-class F1 was {bankmean(1000):.3f} for the 1,000-label proxy and {bank.full_positive_f1.mean():.3f} for the full oracle. The corresponding all-77-intent **human-training** control was {humanbank[humanbank.training==1000].f1.mean():.3f}. Chung's published 0.700 and 0.707 use a different model and all 77 intents. [Published Table 5](https://arxiv.org/html/2603.15970v1#S5.T5)

![End-to-end savings by matches per table](artifacts/workplan-no-jev-v1/figures/cost-by-matches.png)

## Limitations and interpretation

Each break-even cell is a retrospective comparison among frozen strategies meeting the target on every measured seed. Several tables share source records across repetitions. Confidence certificates are with respect to the chosen oracle. Class unions are controlled proxies for subtype complexity, and the fixed small set of five paid Banking77 intents limits generalization. The independent local reconstruction uses different embeddings and row IDs from the teammate's original experiments. Cache-hit counts reflect the original requests. A different request order at deployment can change them. Local resource rates and the ¥7.2/$ conversion are scenarios. We report quality failures and infeasible cells alongside savings. [Detailed results and evidence](workplan-results.md)
"""
    (EXP/'workplan-paper-draft.md').write_text(paper)
if __name__=='__main__':publish()
