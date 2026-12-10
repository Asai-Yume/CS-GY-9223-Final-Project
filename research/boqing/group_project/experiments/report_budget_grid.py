"""Dense budget heatmaps, cost curves and descriptive best-on-grid selections."""
import csv
import json
import os

os.environ.setdefault('MPLCONFIGDIR','/private/tmp/de-dense-budget-mpl')
os.environ.setdefault('XDG_CACHE_HOME','/private/tmp/de-dense-budget-cache')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

from budget_grid import DEST,ROOT,BUDGETS,NEW_BUDGETS,METHODS
from grid_ab import LEVELS

NAMES={'random':'Random','nearest_neighbor':'NN','query_guided':'Query-guided'}


def directories(setting,budget):
    if budget==1000:return [ROOT/setting[k] for k in ['main_results_directory','query_guided_directory']]
    if budget==2000:return [ROOT/setting['budget2000_directory']]
    return [ROOT/setting['dense_directory']/f'budget-{budget:04d}']


def collect():
    settings=json.loads((DEST/'settings.json').read_text());summary=[];count=0;f1_stats={}
    with (DEST/'grid-runs.csv').open('w',encoding='utf-8-sig',newline='') as target:
        writer=None
        for setting in settings:
            for budget in BUDGETS:
                for directory in directories(setting,budget):
                    meta={**setting,'training_budget':budget,'result_directory':str(directory.relative_to(ROOT))}
                    summary.extend({**meta,**r} for r in json.loads((directory/'policy-summary.json').read_text()))
                    with (directory/'policy-runs.csv').open(encoding='utf-8-sig') as source:
                        for row in csv.DictReader(source):
                            record={**meta,**row}
                            if writer is None:writer=csv.DictWriter(target,fieldnames=list(record));writer.writeheader()
                            writer.writerow(record);count+=1
                            key=(meta['result_directory'],row['method'],row['execution'],row['audit_group'])
                            value=float(row['final_reference_f1'])
                            stat=f1_stats.setdefault(key,{'count':0,'sum':0.,'min':1.,'max':0.})
                            stat['count']+=1;stat['sum']+=value
                            stat['min']=min(stat['min'],value);stat['max']=max(stat['max'],value)
    assert len(summary)==2280 and count==119700
    for r in summary:
        stat=f1_stats[r['result_directory'],r['method'],r['execution'],r['audit_group']]
        assert stat['count']==r['runs']
        # Average each run's F1; do not compute F1 from averaged P and R.
        r.update({'mean_final_reference_f1':stat['sum']/stat['count'],
                  'min_final_reference_f1':stat['min'],'max_final_reference_f1':stat['max']})
    primary=[r for r in summary if r['audit_group']=='primary_repeated' and r['execution']=='score_routing']
    assert len(primary)==570 and all(r['runs']==100 for r in primary)
    return settings,summary,primary


def save_csv(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def heatmap(primary,n,metric):
    assert metric in ['precision','recall','f1','pass-rate','api-savings']
    is_pass=metric=='pass-rate';is_cost=metric=='api-savings'
    titles={'precision':'Precision','recall':'Recall','f1':'F1','pass-rate':'Pass rate: both P and R meet 90%',
            'api-savings':'Cost: API savings relative to Full scan'}
    fig,axes=plt.subplots(1,3,figsize=(15.5,12.2))
    cmap=plt.get_cmap('RdYlBu_r')
    for j,method in enumerate(METHODS):
        ax=axes[j]
        cells=[[next(r for r in primary if r['n']==n and r['method']==method and r['training_budget']==b and r['prevalence']==p)
                for _,p in LEVELS] for b in BUDGETS]
        def value(r):
            if is_pass:return r['reference_quality_pass_count']
            if is_cost:return 100*r['mean_api_savings_fraction']
            return 100*r['mean_final_reference_'+metric]
        values=np.array([[value(r) for r in row] for row in cells])
        im=ax.imshow(values,cmap=cmap,vmin=0,vmax=100,aspect='auto',interpolation='nearest')
        for y,row in enumerate(cells):
            for x,r in enumerate(row):
                label=f"{value(r):.0f}" if is_pass else f"{value(r):.1f}"
                if is_cost and r['reference_quality_pass_count']<100:
                    label+='*';ax.add_patch(Rectangle((x-.5,y-.5),1,1,fill=False,hatch='//',edgecolor=(0,0,0,.22),linewidth=0))
                rgb=cmap(values[y,x]/100)[:3]
                color='white' if np.dot(rgb,[.299,.587,.114])<.48 else '#0f172a'
                ax.text(x,y,label,ha='center',va='center',fontsize=9,color=color)
        ax.set_title(NAMES[method],fontsize=15,loc='left',pad=10)
        ax.set_xticks(range(5),[f'{p*100:g}%' for _,p in LEVELS])
        ax.set_yticks(range(len(BUDGETS)),[f'{b:,}' for b in BUDGETS])
        ax.set_ylabel('Training labels (tested levels)');ax.set_xlabel('Reference positive prevalence',labelpad=8)
        ax.set_xticks(np.arange(-.5,5,1),minor=True);ax.set_yticks(np.arange(-.5,len(BUDGETS),1),minor=True)
        ax.grid(which='minor',color='white',linewidth=.7);ax.tick_params(which='minor',left=False,bottom=False)
        for spine in ax.spines.values():spine.set_visible(False)
    title=titles[metric]+(' (continuous metric)' if not is_pass and not is_cost else '')
    fig.suptitle(f'{title} | {n:,} rows',x=.045,y=.975,ha='left',fontsize=17)
    fig.text(.045,.94,'19 training budgets x5 prevalence levels | Same LR C10, gate .030, oracle, audit and causal sampling prefixes',fontsize=10,color='#475569')
    fig.subplots_adjust(left=.075,right=.91,top=.88,bottom=.12,wspace=.32)
    cax=fig.add_axes([.94,.24,.012,.53]);cb=fig.colorbar(im,cax=cax,ticks=[0,25,50,75,100])
    cb.set_label('Passing runs /100' if is_pass else ('Mean API savings (%)' if is_cost else f'Mean reference {titles[metric]} (%)'),labelpad=10)
    if is_pass:note='Auxiliary threshold view: a pass count is NOT a quality score. Read continuous Precision / Recall / F1 separately.'
    elif is_cost:note='Warm = greater nominal savings. Hatched * = some runs miss the P/R targets; continuous quality is shown separately.'
    else:note='Continuous mean metric: no threshold clipping or pass/fail conversion. Final pipeline includes audit / fallback corrections.'
    fig.text(.045,.065,note,fontsize=10,color='#334155')
    fig.text(.045,.038,'Each cell: 5 models x20 audit draws. Unequally spaced tested budgets shown as categories. API-only; no new API calls.',fontsize=9,color='#64748b')
    kind=metric
    for ext in ['png','pdf']:fig.savefig(DEST/f'{kind}-heatmap-{n//1000}k.{ext}',dpi=180)
    if metric=='f1':
        # Existing generic quality links now point to continuous F1, explicitly titled.
        for ext in ['png','pdf']:fig.savefig(DEST/f'quality-heatmap-{n//1000}k.{ext}',dpi=180)
    plt.close(fig)


def curves(primary):
    fig,axes=plt.subplots(2,3,figsize=(15.5,9))
    colors=['#0f766e','#2563eb','#d97706','#7c3aed','#64748b']
    for i,n in enumerate([10000,50000]):
        for j,method in enumerate(METHODS):
            ax=axes[i,j]
            for (name,p),color in zip(LEVELS,colors):
                rows=[next(r for r in primary if r['n']==n and r['method']==method and r['prevalence']==p and r['training_budget']==b) for b in BUDGETS]
                ax.plot(BUDGETS,[100*r['mean_api_savings_fraction'] for r in rows],marker='o',markersize=3,color=color,label=f'{p*100:g}%')
                bad=[r for r in rows if r['reference_quality_pass_count']<100]
                ax.scatter([r['training_budget'] for r in bad],[100*r['mean_api_savings_fraction'] for r in bad],marker='x',color=color,s=28)
            ax.set(title=f'{NAMES[method]} | {n:,} rows',xlabel='Training labels',ylabel='API savings (%)',ylim=(-3,100))
            ax.grid(alpha=.15);ax.spines[['top','right']].set_visible(False)
    axes[0,0].legend(title='Prevalence',fontsize=8,ncol=3,frameon=False)
    fig.suptitle('Cost vs training budget: connected tested points, fixed gate .030',fontsize=16)
    fig.text(.5,.02,'x markers: some runs miss P/R targets. Means over 5 seeds x20 audits; lines do not estimate untested optima. API-only.',ha='center',fontsize=10,color='#475569')
    fig.tight_layout(rect=[0,.06,1,.95])
    for ext in ['png','pdf']:fig.savefig(DEST/f'cost-budget-curves.{ext}',dpi=180)
    plt.close(fig)


def best_rows(settings,primary):
    best=[]
    for setting in settings:
        for method in METHODS:
            rs=[r for r in primary if r['key']==setting['key'] and r['method']==method]
            feasible=[r for r in rs if r['reference_quality_pass_count']==100]
            chosen=min(feasible,key=lambda r:(r['mean_api_cost_cny'],r['training_budget'])) if feasible else None
            old=[r for r in rs if r['training_budget'] in [1000,2000] and r['reference_quality_pass_count']==100]
            old_best=min(old,key=lambda r:r['mean_api_cost_cny']) if old else None
            best.append({'setting':setting['key'],'n':setting['n'],'prevalence':setting['prevalence'],'method':method,
                'all_runs_feasible_budgets':';'.join(str(r['training_budget']) for r in feasible),
                'chosen_budget':chosen['training_budget'] if chosen else None,
                'at_lower_grid_edge':chosen['training_budget']==min(BUDGETS) if chosen else False,
                'at_upper_grid_edge':chosen['training_budget']==max(BUDGETS) if chosen else False,
                'mean_API_cost_cny':chosen['mean_api_cost_cny'] if chosen else None,
                'API_savings_fraction':chosen['mean_api_savings_fraction'] if chosen else None,
                'mean_reference_precision':chosen['mean_final_reference_precision'] if chosen else None,
                'mean_reference_recall':chosen['mean_final_reference_recall'] if chosen else None,
                'min_reference_precision':chosen['min_final_reference_precision'] if chosen else None,
                'min_reference_recall':chosen['min_final_reference_recall'] if chosen else None,
                'old1000or2000_best_cost_cny':old_best['mean_api_cost_cny'] if old_best else None,
                'additional_API_reduction_cny':old_best['mean_api_cost_cny']-chosen['mean_api_cost_cny'] if old_best and chosen else None,
                'selection_scope':'descriptive best among19 tested budgets; no independent confirmation'})
    return best


def main():
    verification=json.loads((DEST/'verification.json').read_text());assert verification['new_policy_runs_verified']==107100
    settings,summary,primary=collect()
    best=best_rows(settings,primary)
    save_csv(DEST/'grid-summary.csv',summary);save_csv(DEST/'primary-gate-summary.csv',primary)
    save_csv(DEST/'best-tested-budgets.csv',best)
    (DEST/'best-tested-budgets.json').write_text(json.dumps(best,indent=2)+'\n')
    for n in [10000,50000]:
        for metric in ['precision','recall','f1','pass-rate','api-savings']:heatmap(primary,n,metric)
    curves(primary)
    rel='artifacts/'+DEST.name+'/'
    lines=['# Dense training-budget grid：19档budget ×5档positives','',
        'Budgets：'+', '.join(f'{b:,}' for b in BUDGETS)+'。10k /50k各比较Random、NN、Query-guided，其他设置保持原样。每个N /method对应19×5矩阵；没有新增prevalence levels或data。','',
        f"新增107,100次policy replay、2,550个budget-specific training attempts，其中{verification['new_LR_fits']}个LR fits、{verification['new_one_class_failures']}个one-class failures。150条canonical trajectories延长到5,000，其1,000 /2,000 prefix与旧run相同。原12,600次results保留，总119,700次replay；新增API calls /spending均0。",'',
        '加密grid揭示了method与budget的交互：50k /1%的NN最低mean API cost出现在1,250；50k /0.5%的NN仍在1,000，而Query-guided在本轮上界5,000取得最低mean API cost。更多training不保证单调降低cost；5,000处的最低值也不能说明已经定位turnover。具体数字与quality条件见下表。','',
        '本轮未扩大所有100个runs均满足reference targets的tested setting /method范围。Heatmaps中的final quality包含audit /fallback，不能将高quality自动解释为standalone proxy成功。Budget是label数量：5,000占10k pool的50%，占50k pool的10%，因此两个N分别展示。','',
        '## Continuous quality heatmaps','',
        '按用户2026-12-09反馈，主图改为连续的Precision、Recall和F1。先前的0 /100是达标的runs数量，不是quality分数；precision从60%升到85%应在主图中直接显示，不能因为仍低于90%而都画成0。原pass-rate图仅保留为辅助criteria view。该展示修订没有重跑实验或更改90% /90%的cost comparison targets，原frozen plan保持原样。','',
        '每格颜色和数字为完整pipeline相对dataset reference的mean metric（百分比），不做threshold clipping。F1先按每个run计算2PR/(P+R)，再对100个runs取mean；不是从mean P /R重新算F1。100个runs是5个models各20个audit draws，不是100个独立queries。','',
        'Precision /Recall分别看，F1作综合指标：F1高于90%不代表P和R都高于90%。原criteria只用于另外判断哪些API savings满足指定quality约束，不应替代连续performance分析。低budget可能借助full fallback得到高final quality，因此还须结合cost /census；这些图不是standalone LR的分数。','']
    for n in [50000,10000]:
        lines += [f'### {n:,} rows','']
        for metric,label in [('precision','Precision'),('recall','Recall'),('f1','F1')]:
            lines += [f'![Continuous {label}: {n:,} rows]({rel}{metric}-heatmap-{n//1000}k.png)','']
        lines += [f'![API savings: {n:,} rows]({rel}api-savings-heatmap-{n//1000}k.png)','',
                  f'[辅助pass-rate图（不是quality分数）]({rel}pass-rate-heatmap-{n//1000}k.png)','']
    lines += ['## Cost-vs-budget curves','',f'![Cost curves]({rel}cost-budget-curves.png)','',
        '曲线使用真实budget坐标，连接已测点；heatmaps将不等间隔的19档作为categorical rows。曲线不是未测budget的插值估计，也不是精确break-even boundary。','',
        '## 每个setting /method的best tested budget','',
        '只在该cell全部100个primary runs均满足reference targets的budgets中，选择最低mean API cost；没有可行budget则写infeasible。该选择使用本轮development results，不能视为unbiased future performance，不自动改global default。所有methods接受相同budget grid，threshold均固定0.030。标为upper edge的5,000只是本轮最大tested budget，尚未定位更大budget是否继续改善或何处发生turnover。','',
        '| N | Positives | Method | Best tested budget | Mean API cost | API savings | Mean reference P /R | 比旧1,000 /2,000中的最好结果再省 |',
        '| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |']
    for r in best:
        if r['chosen_budget'] is None:
            lines.append(f"| {r['n']:,} | {r['prevalence']:.2%} | {NAMES[r['method']]} | infeasible | — | — | — | — |")
        else:
            delta=f"¥{r['additional_API_reduction_cny']:.6f}" if r['additional_API_reduction_cny'] is not None else '旧两档均不可行'
            budget_label=f"{r['chosen_budget']:,}"+(' (upper edge)' if r['at_upper_grid_edge'] else '')
            lines.append(f"| {r['n']:,} | {r['prevalence']:.2%} | {NAMES[r['method']]} | {budget_label} | ¥{r['mean_API_cost_cny']:.6f} | {r['API_savings_fraction']:.2%} | {r['mean_reference_precision']:.2%} /{r['mean_reference_recall']:.2%} | {delta} |")
    lines += ['', '## One-class与cost accounting','',
        '下表按150个model configurations /budget计数，未训练成功的case仍进入final pipeline、fallback和cost统计。找到更多training positives只是mechanism diagnostic，不直接等于payoff。','',
        '| Budget | One-class models /150 | All-runs reference-feasible gate cells /30 |',
        '| ---: | ---: | ---: |']
    for b in BUDGETS:
        rs=[r for r in primary if r['training_budget']==b]
        lines.append(f"| {b:,} | {sum(r['one_class_count']//20 for r in rs)} | {sum(r['reference_quality_pass_count']==100 for r in rs)} |")
    lines += ['', 'Training、routing、audit、remaining fallback按互斥row masks计费，paid labels只付一次。所有cache responses的usage仍按每policy各自访问的rows计入logical API cost，不能把cache当免费，也不能把119,700个replay costs加成实际账单。本轮无新provider requests。API-only口径下census的费用等于Full scan；额外local cost仍可能让完整monetary cost更高。','',
        '## Verification与边界','',
        '- 原inputs、embeddings、50,475条real responses和1,000 /2,000 results的frozen hashes未改变。150条canonical trajectories的未查询label扰动检查通过；全部2,550个新budget models使用对应prefix，旧300个prefix matches也通过。',
        '- 107,100个新runs的stage masks、audit bounds /stopping、outputs、reference /oracle metrics和API costs独立重建。Budget100的三种samplers在同seed /execution下output与API cost一致，共4,200个cross-method comparisons通过。',
        '- Reference labels只参与evaluation，sampler只有按batch揭示的oracle labels。每个budget仅用对应prefix训练；较大budget发现的labels不用于较小budget模型。',
        '- Sampler timings是同一5,000-step trajectory的cumulative prefix estimates，不是读取cached prefixes的几毫秒。Pure audit interval memoization保持算法和数值不变，但影响CPU timing；不与旧timings作speedup比较。完整cold embedding和hardware monetary bill未新测。',
        '- Raw LR score0.030保持固定，没有per-budget threshold optimization或probability calibration。Full scan自身的reference precision在extremely rare settings也可能失败，oracle-relative audit无法保证纠正oracle-reference disagreement。',
        '- 所有budgets、sizes和prevalences存在大量data /model-prefix overlap。这是dependent development sweep，不是新的independent confirmation；best-on-grid选择需要fresh data验证后才能推广。',
        '- Direct score0.5 controls、original-five audits、全部failures、pre-audit quality与stage breakdown都保留在CSV中。热力图只展示primary gate；当前global default未自动改变。','',
        '## 文件','',
        '- [Frozen plan](../training-budget-grid-plan.md)',
        f'- [Verification]({rel}verification.json)',f'- [All2280 summary groups]({rel}grid-summary.csv)',
        f'- [Primary gate570 cells]({rel}primary-gate-summary.csv)',f'- [All119700 policy runs]({rel}grid-runs.csv)',
        f'- [Best tested budgets]({rel}best-tested-budgets.csv)',
        f'- [50k Precision PDF]({rel}precision-heatmap-50k.pdf)',f'- [50k Recall PDF]({rel}recall-heatmap-50k.pdf)',
        f'- [50k F1 PDF]({rel}f1-heatmap-50k.pdf)',f'- [50k savings PDF]({rel}api-savings-heatmap-50k.pdf)',
        f'- [10k Precision PDF]({rel}precision-heatmap-10k.pdf)',f'- [10k Recall PDF]({rel}recall-heatmap-10k.pdf)',
        f'- [10k F1 PDF]({rel}f1-heatmap-10k.pdf)',f'- [10k savings PDF]({rel}api-savings-heatmap-10k.pdf)','']
    (ROOT/'training-budget-grid-report.md').write_text('\n'.join(lines))
    print(json.dumps({'report':str(ROOT/'training-budget-grid-report.md'),'budgets':BUDGETS,
        'new_policy_runs':107100,'summary_cells':570,'new_API_calls':0,
        'setting_method_pairs_with_feasible_budget':sum(r['chosen_budget'] is not None for r in best)}),flush=True)


if __name__=='__main__':main()
