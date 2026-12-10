"""Budget/prevalence heatmaps and paired cost/quality comparisons from verified runs."""
import csv
import json
import os

os.environ.setdefault('MPLCONFIGDIR','/private/tmp/de-budget-ab-mpl')
os.environ.setdefault('XDG_CACHE_HOME','/private/tmp/de-budget-ab-cache')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

from budget_ab import DEST, ROOT, METHODS
from grid_ab import LEVELS

NAMES={'random':'Random','nearest_neighbor':'NN','query_guided':'Query-guided'}


def collect():
    settings=json.loads((DEST/'settings.json').read_text()); summary=[]; runs=[]
    for setting in settings:
        for budget,key in [(1000,'main_results_directory'),(1000,'query_guided_directory'),(2000,'budget2000_directory')]:
            directory=ROOT/setting[key]
            meta={**setting,'training_budget':budget,'result_directory':str(directory.relative_to(ROOT))}
            summary.extend({**meta,**r} for r in json.loads((directory/'policy-summary.json').read_text()))
            with (directory/'policy-runs.csv').open(encoding='utf-8-sig') as source:
                runs.extend({**meta,**r} for r in csv.DictReader(source))
    assert len(summary)==240 and len(runs)==12600
    assert len({(r['result_directory'],r['run_id']) for r in runs})==12600
    primary=[r for r in summary if r['audit_group']=='primary_repeated' and r['execution']=='score_routing']
    assert len(primary)==60 and all(r['runs']==100 for r in primary)
    return settings,summary,runs,primary


def heatmap(primary,kind):
    quality=kind=='quality'
    fig,axes=plt.subplots(2,3,figsize=(17.4,8.6))
    cmap=plt.get_cmap('RdYlBu_r')
    for i,n in enumerate([10000,50000]):
        for j,method in enumerate(METHODS):
            ax=axes[i,j]
            rows=[[next(r for r in primary if r['n']==n and r['method']==method and r['training_budget']==b and r['prevalence']==p)
                   for _,p in LEVELS] for b in [1000,2000]]
            values=np.array([[r['reference_quality_pass_count']/r['runs']*100 if quality else r['mean_api_savings_fraction']*100 for r in row] for row in rows])
            im=ax.imshow(values,cmap=cmap,vmin=0,vmax=100,aspect='auto',interpolation='nearest')
            for y,row in enumerate(rows):
                for x,r in enumerate(row):
                    if quality:
                        label=f"{r['reference_quality_pass_count']}/100\nP {r['mean_final_reference_precision']*100:.1f}%\nR {r['mean_final_reference_recall']*100:.1f}%"
                    else:
                        label=f"{r['mean_api_savings_fraction']*100:.1f}%\n¥{r['mean_api_cost_cny']:.3f}"
                        if r['reference_quality_pass_count']<100:
                            ax.add_patch(Rectangle((x-.5,y-.5),1,1,fill=False,hatch='//',edgecolor=(0,0,0,.25),linewidth=0))
                            label+=' *'
                    rgb=cmap(np.clip(values[y,x]/100,0,1))[:3]
                    color='white' if np.dot(rgb,[.299,.587,.114])<.48 else '#0f172a'
                    ax.text(x,y,label,ha='center',va='center',fontsize=10,color=color,fontweight='medium')
            ax.set_title(f'{NAMES[method]} | {n:,} rows',loc='left',fontsize=13,pad=12)
            ax.set_xticks(range(5),[f'{p*100:g}%' for _,p in LEVELS])
            ax.set_yticks(range(2),['1,000','2,000'])
            ax.set_xlabel('Reference positive prevalence',labelpad=8)
            ax.set_ylabel('Training labels')
            ax.set_xticks(np.arange(-.5,5,1),minor=True); ax.set_yticks(np.arange(-.5,2,1),minor=True)
            ax.grid(which='minor',color='white',linewidth=2); ax.tick_params(which='minor',bottom=False,left=False)
            for spine in ax.spines.values(): spine.set_visible(False)
    title='Quality: do both precision and recall meet 90%?' if quality else 'Cost: API savings relative to Full scan'
    fig.suptitle(title,fontsize=20,x=.04,ha='left',y=.98)
    fig.text(.04,.925,'Budget 1,000 vs 2,000 | Same rows, sampling prefix, LR C10, gate .030, oracle and audit',fontsize=11,color='#475569')
    fig.subplots_adjust(left=.06,right=.90,top=.84,bottom=.15,hspace=.70,wspace=.27)
    cax=fig.add_axes([.93,.25,.014,.49])
    cb=fig.colorbar(im,cax=cax,ticks=[0,25,50,75,100])
    cb.set_label('Observed quality pass rate (%)' if quality else 'Mean API savings (%)',labelpad=12)
    note=('Warm = more passing runs; cell P / R are mean FINAL pipeline metrics, not standalone LR quality.' if quality else
          'Warm = greater nominal savings. Hatched * cells have quality failures; cheap does not automatically mean feasible payoff.')
    fig.text(.04,.065,note,fontsize=10,color='#334155')
    fig.text(.04,.032,'Each cell: 5 training seeds x20 audit draws. Dependent DBpedia pools; API-only costs. No new API calls.',fontsize=10,color='#64748b')
    fig.savefig(DEST/f'{kind}-heatmap.png',dpi=180)
    fig.savefig(DEST/f'{kind}-heatmap.pdf')
    plt.close(fig)


def paired_comparison(settings,primary,runs):
    paired=[]
    for setting in settings:
        for method in METHODS:
            a,b=[next(r for r in primary if r['key']==setting['key'] and r['method']==method and r['training_budget']==budget) for budget in [1000,2000]]
            deltas=[]
            for seed in [11,23,37,53,71]:
                per_budget=[]
                for budget in [1000,2000]:
                    rs=[r for r in runs if r['key']==setting['key'] and r['method']==method and r['training_budget']==budget and r['audit_group']=='primary_repeated' and r['execution']=='score_routing' and int(r['model_seed'])==seed]
                    assert len(rs)==20
                    per_budget.append(float(np.mean([float(r['api_cost_cny']) for r in rs])))
                deltas.append(per_budget[1]-per_budget[0])
            record={**setting,'method':method,'budget1000_cost':a['mean_api_cost_cny'],'budget2000_cost':b['mean_api_cost_cny'],
                    'delta_API_cost_cny':b['mean_api_cost_cny']-a['mean_api_cost_cny'],
                    'budget1000_savings':a['mean_api_savings_fraction'],'budget2000_savings':b['mean_api_savings_fraction'],
                    'budget1000_reference_passes':a['reference_quality_pass_count'],'budget2000_reference_passes':b['reference_quality_pass_count'],
                    'delta_precision_percentage_points':100*(b['mean_final_reference_precision']-a['mean_final_reference_precision']),
                    'delta_recall_percentage_points':100*(b['mean_final_reference_recall']-a['mean_final_reference_recall']),
                    'budget2000_lower_cost_seeds':sum(d< -1e-10 for d in deltas),'paired_seed_cost_deltas':deltas}
            for stage in ['training','routing','audit','fallback']:
                record['delta_'+stage+'_cost_cny']=b['mean_'+stage+'_cost_cny']-a['mean_'+stage+'_cost_cny']
            assert abs(sum(record['delta_'+s+'_cost_cny'] for s in ['training','routing','audit','fallback'])-record['delta_API_cost_cny'])<1e-9
            paired.append(record)
    return paired


def save_csv(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as target:
        writer=csv.DictWriter(target,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def main():
    verification=json.loads((DEST/'verification.json').read_text()); assert verification['new_policy_runs_verified']==6300
    settings,summary,runs,primary=collect()
    paired=paired_comparison(settings,primary,runs)
    for kind in ['quality','api-savings']: heatmap(primary,kind)
    for name,rows in [('budget-summary.csv',summary),('budget-runs.csv',runs),('paired-budget-comparison.csv',paired)]: save_csv(DEST/name,rows)
    (DEST/'paired-budget-comparison.json').write_text(json.dumps(paired,indent=2)+'\n')
    rel='artifacts/'+DEST.name+'/'
    lines=['# Training budget1,000 vs2,000：cost与quality A/B','',
           '本轮只增加training budget；保持原10个DBpedia film pools、三种samplers、初始100条、batch10、20% exploration、frozen MiniLM、balanced LR C10、gate0.030、DeepSeek non-thinking和原audit。2,000的前1,000个training IDs与原trajectory逐项一致，audit RNG salt也保持1000。原budget1,000结果未重跑或改写。','',
           f"新增150条trajectories：{verification['new_LR_fits']}个LR fits、{verification['new_one_class_failures']}个one-class failures；6,300个新policy replays验证通过。与旧6,300个合并共12,600个unique cells，所有failures保留。新增API calls /spending均0；cache中的labels仍计入各policy的logical cost。",'',
           '## 两张heatmaps怎么读','',
           '横轴是reference positives比例，纵轴是training budget；每个method一个panel，10k与50k分行。Quality颜色是reference precision /recall同时≥90%的observed pass rate，cell另写mean P /R；这是完整pipeline metrics，包含已付费oracle answers和audit corrections，不是standalone LR。每cell为5个models各20个audit draws，不是100个独立queries。','',
           f'![Quality heatmap]({rel}quality-heatmap.png)','',
           'API savings颜色和标注按相对Full scan的mean计算；每cell另标mean人民币API cost。斜线与*表示至少一个run未满足reference targets，因此不能仅凭这格的低cost宣布quality-constrained payoff。尚未扣local monetary cost。','',
           f'![API savings heatmap]({rel}api-savings-heatmap.png)','',
           '## Budget A/B：所有primary gate comparisons','',
           '每个training seed先平均20次audit，再比较两个budgets；Δcost=budget2000−budget1000，负数表示增加training后整体API cost反而更低。下表reference passes必须和cost一起看。没有按最好seed或成功runs筛选。','',
           '| N | Positives | Method | 1,000 cost /savings | 2,000 cost /savings | ΔAPI cost | Passes1,000→2,000 | 2,000更便宜seeds /5 |',
           '| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |']
    for r in paired:
        lines.append(f"| {r['n']:,} | {r['prevalence']:.2%} | {NAMES[r['method']]} | ¥{r['budget1000_cost']:.4f} /{r['budget1000_savings']:.2%} | ¥{r['budget2000_cost']:.4f} /{r['budget2000_savings']:.2%} | ¥{r['delta_API_cost_cny']:+.4f} | {r['budget1000_reference_passes']}→{r['budget2000_reference_passes']} | {r['budget2000_lower_cost_seeds']}/5 |")
    lines += ['', '## 多花training的钱是否被抵消','',
              '下表分别列出四个stages的API cost变化；四项相加等于上表ΔAPI cost。所有阶段按unique rows计费，训练过的rows后续不重复收费。Census可由audit读完所有unknown rows造成，remaining fallback为0也可能已支付Full scan。','',
              '| N | Positives | Method | Δtraining ¥ | Δrouting ¥ | Δaudit ¥ | Δfallback ¥ | Δtotal ¥ |',
              '| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |']
    for r in paired:
        lines.append(f"| {r['n']:,} | {r['prevalence']:.2%} | {NAMES[r['method']]} | "+' | '.join(f"{r['delta_'+s+'_cost_cny']:+.6f}" for s in ['training','routing','audit','fallback'])+f" | {r['delta_API_cost_cny']:+.6f} |")
    lines += ['', '## Quality与discovery diagnostics','',
              'Training positives统计DeepSeek yes labels；pre-audit recall衡量gate初始output相对DeepSeek的recall，没有包含之后audit发现的positives。One-class models不具备proxy scores，pre-audit mean将它们排除并单列count；final quality和cost汇总仍包含它们。','',
              '| N | Positives | Method | Budget | Training positives | Pre-audit oracle recall | Final reference P /R | Reference passes | Census | One-class models /5 |',
              '| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for r in primary:
        rs=[x for x in runs if x['key']==r['key'] and x['method']==r['method'] and x['training_budget']==r['training_budget'] and x['audit_group']=='primary_repeated' and x['execution']=='score_routing']
        recalls=[float(x['pre_oracle_recall']) for x in rs if x['pre_oracle_recall']!='']
        pre=f'{np.mean(recalls):.2%}' if recalls else 'N/A'
        lines.append(f"| {r['n']:,} | {r['prevalence']:.2%} | {NAMES[r['method']]} | {r['training_budget']} | {r['mean_training_positives']:.1f} | {pre} | {r['mean_final_reference_precision']:.2%} /{r['mean_final_reference_recall']:.2%} | {r['reference_quality_pass_count']}/100 | {r['census_count']}/100 | {r['one_class_count']//20}/5 |")
    finish(lines,settings,summary,primary,paired,verification,rel)


def finish(lines,settings,summary,primary,paired,verification,rel):
    feasible=[r for r in paired if r['budget1000_reference_passes']==r['budget2000_reference_passes']==100]
    improved=[r for r in feasible if r['delta_API_cost_cny']< -1e-9]
    regressions=[r for r in paired if r['budget1000_reference_passes']==100 and r['budget2000_reference_passes']<100]
    rescues=[r for r in paired if r['budget1000_reference_passes']<100 and r['budget2000_reference_passes']==100]
    one_class={budget:sum(r['one_class_count']//20 for r in primary if r['training_budget']==budget) for budget in [1000,2000]}
    lines += ['', '## 本轮观察','',
              f'- 30个gate A/B pairs中，{len(feasible)}个pairs的两个budgets均100/100达标；其中{len(improved)}个在budget2000时mean API cost更低。',
              f'- 从未全部达标变为100/100达标的pairs：{len(rescues)}；从100/100变为部分或全部失败的pairs：{len(regressions)}。这些是本批dependent pools的描述性结果，不是population概率。',
              f"- 每个budget共150条trajectories；one-class failures从{one_class[1000]}减少到{one_class[2000]}。更多training缓解了找不到positive、无法训练LR的问题，但本轮没有扩大所有runs都满足reference targets的tested region。"]
    for method in ['query_guided','nearest_neighbor']:
        r=next(r for r in paired if r['key']=='p0p5pct-50k' and r['method']==method)
        lines.append(f"- 50k /0.5%的{NAMES[method]}：增加training cost ¥{r['delta_training_cost_cny']:.4f}，routing cost变化¥{r['delta_routing_cost_cny']:+.4f}，audit变化¥{r['delta_audit_cost_cny']:+.4f}，最终total API cost变化¥{r['delta_API_cost_cny']:+.4f}。不能只看training positive yield或routing节约。")
    for r in paired:
        if r['n']==50000 and r['method']=='nearest_neighbor':
            lines.append(f"- 50k /{r['prevalence']:.2%}，NN：API savings {r['budget1000_savings']:.2%}→{r['budget2000_savings']:.2%}，reference passes {r['budget1000_reference_passes']}→{r['budget2000_reference_passes']}/100。")
    lines += ['', '## 边界与verification','',
              '- Budget2000使用相同raw LR score threshold0.030；更多training会改变score distribution，但本轮没有重新tune threshold或做probability calibration。这回答固定execution policy下增加training的效果，不是为两个budgets分别优化后的最好结果。',
              '- Full scan自身的reference quality随prevalence下降而下降，保持原baseline：50k在1% /0.5% /0.2% /0.1% /0.05%的precision分别96.51% /93.26% /84.62% /73.53% /58.14%。更好的training不自动纠正DeepSeek与reference的disagreement；oracle-relative audit也不提供该保证。',
              '- Training /routing /audit /fallback计费全部按raw response usage重建；没有新provider request，也没有把12,600个logical costs累加成实际支出。当前currency估值沿用历史中国区pricing，不是invoice或新报价。',
              '- Local sampler /fit /audit timings保存在全部CSV；Query-guided scoring单列每query一次。Vectors复用，但deployment embeddings不免费。未测完整cold setup或hardware monetary bill，cost结论仍是API-only；budget1000 timings来自旧run，不作跨次runtime speedup推断。',
              '- Direct proxy score0.5 +同audit也完整保存在CSV，和gate使用相同training IDs /scores。Heatmaps只展示primary gate；original-five与20 repeated audits分开，所有failures和one-class runs保留。',
              f"- Verification：{verification['training_prefix_checks']}个training prefix一致；{verification['unqueried_label_perturbation_checks']}个unqueried-label perturbation检查；6,300个新runs逐row masks /audit bounds /outputs /metrics /costs复算；全部old results、inputs、embeddings和50,475条real responses的frozen hashes不变。",
              '- 同一pool的多budgets、prevalences和sizes高度相关；只有两个budget值，不插值最优budget，不声称跨dataset成立。当前default配置保留，任何后续budget选择需要明确适用setting。','',
              '## 文件','',
              '- [Frozen A/B plan](../training-budget-ab-plan.md)',
              f'- [Frozen hashes]({rel}frozen-before-evaluation.json)',
              f'- [Verification]({rel}verification.json)',
              f'- [All summary groups]({rel}budget-summary.csv)',
              f'- [All12,600 policy cells]({rel}budget-runs.csv)',
              f'- [Paired A/B table]({rel}paired-budget-comparison.csv)',
              f'- [Quality PDF]({rel}quality-heatmap.pdf)',
              f'- [API savings PDF]({rel}api-savings-heatmap.pdf)','']
    (ROOT/'training-budget-ab-report.md').write_text('\n'.join(lines))
    print(json.dumps({'report':str(ROOT/'training-budget-ab-report.md'),'new_API_calls':0,
                      'both_budgets_all_runs_feasible_pairs':len(feasible),'feasible_pairs_with_lower_cost_at2000':len(improved),
                      'rescued_all_runs_quality_pairs':len(rescues),'lost_all_runs_quality_pairs':len(regressions)}),flush=True)


if __name__=='__main__':
    main()
