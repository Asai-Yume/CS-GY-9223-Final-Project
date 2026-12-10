"""Cost frontiers and diagnostic summaries on frozen tables; no new labeling."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import hypergeom
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import roc_auc_score,brier_score_loss
from prepare import OUT
from ledger import csvout
from token_costs import BUCKETS

SCHEDULES=(('fixed_off_peak',1),('fixed_peak',2))

def price_scenarios(frame):
    for name,factor in SCHEDULES:
        yield frame.assign(price_schedule=name,api_cny=frame.api_cny*factor,full_api_cny=frame.full_api_cny*factor)

def relative_frontier(d,schedule):
    """Compare each run with the full scan on its own table before averaging costs."""
    paired=d.assign(table_seed=d.table_seed.fillna(-1))
    keys=['setting','oracle','table_seed','seed']
    full=paired.loc[paired.method=='S1',keys+['final_precision','final_recall']].rename(columns={'final_precision':'base_p','final_recall':'base_r'})
    paired=paired.merge(full,on=keys,how='left',validate='many_to_one')
    assert paired[['base_p','base_r']].notna().all().all()
    paired['precision_loss']=paired.base_p-paired.final_precision
    paired['recall_loss']=paired.base_r-paired.final_recall
    paired['total']=paired.api_cny+5*(paired.local_policy_seconds+paired.cold_embedding_seconds)/3600
    stats=paired.groupby(['setting','oracle','method','budget'],as_index=False).agg(
        worst_precision_loss=('precision_loss','max'),worst_recall_loss=('recall_loss','max'),
        total_cny=('total','mean'),api_cny=('api_cny','mean'),full_cny=('full_api_cny','mean'),
        precision=('final_precision','mean'),recall=('final_recall','mean'),
        full_precision=('base_p','mean'),full_recall=('base_r','mean'),paid_rows=('labels','mean'),runs=('seed','size'))
    output=[]
    for (setting,oracle),group in stats.groupby(['setting','oracle']):
        expected=25 if setting.startswith('controlled/') else 5
        if len(group[group.runs==expected])!=len(group):continue
        for tolerance in (0.,.01,.02,.05):
            ok=group[(group.worst_precision_loss<=tolerance+1e-12)&(group.worst_recall_loss<=tolerance+1e-12)]
            win=ok.sort_values(['total_cny','method','budget']).iloc[0]
            output.append({**win.to_dict(),'price_schedule':schedule,'tolerance_pp':tolerance*100,'cny_per_hour':5,'cold':True,'saving':1-win.total_cny/win.full_cny})
    return output

def replays():
    from reprice import ensure
    ensure()
    files=sorted((OUT/'replays-v2').glob('*.csv'))
    d=pd.concat([pd.read_csv(f) for f in files],ignore_index=True)
    phases=('training','routing','audit','fallback','target','review')
    costs=['api_cny','full_api_cny','api_saving',*[phase+'_cny' for phase in phases]]
    for col in costs:
        d['receipt_time_'+col]=d[col]
        d[col]=d['standard_'+col]
    d['joint']=(d.final_precision>=.9)&(d.final_recall>=.9)
    d['recall_only']=d.final_recall>=.9
    d['full_scan_fraction']=(d.labels==d.n).astype(float)
    d['fallback_fraction']=(d.fallback_labels>0).astype(float)
    d['oracle_cert_recall']=d.certified|(d.labels==d.n)
    d['oracle_cert_joint']=((d.certified & ((d.precision_lb>=.9)|(d.method=='TAR-target')))|(d.labels==d.n))
    dims=['setting','oracle','method','budget']
    metrics=['n','gold_positives','oracle_positives','final_precision','final_recall','final_f1','raw_lr_precision','raw_lr_recall','pre_audit_precision','pre_audit_recall','api_cny','full_api_cny','api_saving','local_policy_seconds','cold_embedding_seconds','labels','joint','recall_only','oracle_cert_recall','oracle_cert_joint','training_positives','training_labels','routing_labels','audit_labels','fallback_labels','target_labels','review_labels']
    metrics+=['training_cny','routing_cny','audit_cny','fallback_cny','target_cny','review_cny','full_scan_fraction','fallback_fraction','final_fp','final_fn']
    metrics+=['standard_'+col for col in costs]+['receipt_time_'+col for col in costs]
    metrics+=['input_tokens','full_input_tokens',*BUCKETS,*['full_'+k for k in BUCKETS],*[s+'_'+k for s in phases for k in BUCKETS]]
    ag=d.groupby(dims)[metrics].mean().reset_index()
    ag['seeds']=d.groupby(dims).seed.nunique().values
    ag['replays']=d.groupby(dims).size().values
    ag['api_usd_at_7_2']=ag.api_cny/7.2
    ag['api_cost_basis']='fixed_off_peak';ag['fixed_peak_api_cny']=2*ag.api_cny;ag['fixed_peak_full_api_cny']=2*ag.full_api_cny
    ag.to_csv(OUT/'method-comparison.csv',index=False)
    ag[['setting','oracle','method','budget','replays','labels',*BUCKETS,'input_tokens',*['full_'+k for k in BUCKETS],
        'standard_api_cny','standard_full_api_cny','standard_api_saving','fixed_peak_api_cny','fixed_peak_full_api_cny',
        'receipt_time_api_cny','receipt_time_full_api_cny','final_precision','final_recall']].to_csv(OUT/'token-payoff.csv',index=False)
    fronts=[]
    for (schedule,setting,oracle),part in pd.concat(price_scenarios(ag),ignore_index=True).groupby(['price_schedule','setting','oracle']):
        fullrow=part[part.method=='S1'].iloc[0]
        for rule,cond in [('human P/R',part.joint==1),('human recall',part.recall_only==1),
                          ('human P/R + oracle joint certificate',(part.joint==1)&(part.oracle_cert_joint==1)),
                          ('human recall + oracle recall certificate',(part.recall_only==1)&(part.oracle_cert_recall==1))]:
            for hourly in (0,1,5,20):
                for cold in (False,True):
                    required=25 if setting.startswith('controlled/') else 5
                    ok=part.loc[cond&(part.seeds==5)&(part.replays==required)].copy()
                    ok['total']=ok.api_cny+(ok.local_policy_seconds+cold*ok.cold_embedding_seconds)*hourly/3600
                    w=ok.sort_values(['total','method','budget']).head(1)
                    win=None if w.empty else w.iloc[0]
                    fronts.append(dict(setting=setting,oracle=oracle,price_schedule=schedule,n=int(fullrow.n),matches=int(fullrow.gold_positives),rule=rule,cny_per_hour=hourly,cold=cold,winner=None if win is None else win.method,
                            budget=None if win is None else int(win.budget),mean_total_cny=None if win is None else win.total,
                            mean_paid_rows=None if win is None else win.labels,mean_api_cny=None if win is None else win.api_cny,
                            mean_compute_cny=None if win is None else win.total-win.api_cny,mean_total_usd_at_7_2=None if win is None else win.total/7.2,
                            full_cny=fullrow.full_api_cny,full_usd_at_7_2=fullrow.full_api_cny/7.2,saving=None if win is None else 1-win.total/fullrow.full_api_cny,
                            human_precision=None if win is None else win.final_precision,human_recall=None if win is None else win.final_recall))
    pd.DataFrame(fronts).to_csv(OUT/'break-even-frontier.csv',index=False)
    relative=[]
    for s in price_scenarios(d):relative.extend(relative_frontier(s,s.price_schedule.iloc[0]))
    csvout(OUT/'same-quality-frontier.csv',relative)
    return ag
def controlled():
    paths=sorted((OUT/'controlled-grid').glob('*.csv'));scale=sorted((OUT/'controlled-scale').glob('*.csv'))
    if not paths:return
    d=pd.concat([pd.read_csv(p) for p in paths],ignore_index=True)
    d['success']=d.raw_recall>=.9
    d['joint']=(d.final_precision>=.9)&(d.final_recall>=.9)
    cols=['raw_recall','pre_recall','raw_precision','final_precision','final_recall','positives_found','discovery_recall','audit_labels','fallback_labels','labels','success','false_accept','false_reject','joint']
    agg=d.groupby(['group','prevalence','method','budget'])[cols].mean().reset_index()
    agg.to_csv(OUT/'H1-H2-grid.csv',index=False)
    # Macro pooled out-of-fold predictions. Entire predicate identities are held out together.
    r=d[d.method=='S2'].copy()
    r['log_prevalence']=np.log10(r.prevalence);r['log_count']=np.log1p(r.fit_positives);r['log_per_subtype']=np.log1p(r.positives_per_subtype)
    scores=[]
    for name,feats in [('prevalence',['log_prevalence']),('sample-only',['log_count','knn_purity']),('controlled subtype count',['log_per_subtype','knn_purity'])]:
        yp=np.zeros(len(r));groups=r.group.to_numpy()
        for tr,te in LeaveOneGroupOut().split(r,groups=groups):
            m=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000)).fit(r.iloc[tr][feats],r.iloc[tr].success)
            yp[te]=m.predict_proba(r.iloc[te][feats])[:,1]
        scores.append(dict(predictor=name,n=len(r),held_out_unit='predicate',auc_success=roc_auc_score(r.success,yp),brier=brier_score_loss(r.success,yp)))
    csvout(OUT/'H1-held-out.csv',scores)
    pair=d[(d.method.isin(['S2','S4','S4-hybrid'])) & (d.seed.isin([11,23,37,53]))].copy()
    h2=[]
    for rule,metric in [('raw LR','raw_recall'),('discovered or predicted','pre_recall')]:
        for keys,sub in pair.groupby(['group','prevalence','table_seed','seed','method']):
            ok=sub[sub[metric]>=.9];h2.append(dict(zip(['group','prevalence','table_seed','seed','method'],keys),target='recall>=.9',output=rule,first_budget=None if ok.empty else int(ok.budget.min()),reached=not ok.empty))
    h=pd.DataFrame(h2);h.to_csv(OUT/'H2-labels-to-target.csv',index=False)
    if scale:
        s=pd.concat([pd.read_csv(p) for p in scale],ignore_index=True);s['label_fraction']=s.labels/s.n;s['audit_fraction']=s.audit_labels/s.n
        s.groupby(['n','prevalence','method','budget'])[['matches','pre_recall','final_precision','final_recall','labels','label_fraction','audit_fraction','certified','false_accept','false_reject']].mean().reset_index().to_csv(OUT/'H3-scale.csv',index=False)
def floors():
    records=[]
    for N in (10000,50000,100000,250000,500000):
        for p in (.001,.005,.01,.05):
            K=round(N*p);M=N-K
            # First count of unseen matches that would violate recall >= 9/10.
            bad=K//9+1;lo,hi=0,M
            while lo<hi:
                mid=(lo+hi)//2
                if hypergeom.logpmf(0,M,bad,mid)<=np.log(.05):hi=mid
                else:lo=mid+1
            records.append(dict(n=N,prevalence=p,found=K,rejected=M,first_violating_count=bad,min_zero_hit_audit=lo,fraction_table=lo/N,alpha=.05))
    csvout(OUT/'finite-audit-floor.csv',records)
def charts():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mtick
    from matplotlib.colors import Normalize
    p=OUT/'figures';p.mkdir(exist_ok=True)
    front=pd.read_csv(OUT/'break-even-frontier.csv')
    f=front[(front.oracle=='deepseek')&(front.price_schedule=='fixed_off_peak')&(front.cny_per_hour==5)&front.cold]
    matches=f.groupby('setting').matches.first().sort_values()
    names=matches.index.tolist();rules=['human P/R','human recall','human P/R + oracle joint certificate','human recall + oracle recall certificate']
    fig,ax=plt.subplots(figsize=(10,max(3.2,.35*len(names)+1.7)),layout='constrained')
    matrix=f.pivot(index='setting',columns='rule',values='saving').reindex(index=names,columns=rules).to_numpy()
    cmap=plt.get_cmap('YlGnBu').copy();cmap.set_bad('#e1e4e8')
    im=ax.imshow(matrix,cmap=cmap,norm=Normalize(0,1),aspect='auto')
    ax.set_xticks(range(4),['P/R','Recall','P/R + oracle\ncertificate','Recall + oracle\ncertificate'])
    ax.set_yticks(range(len(names)),[n.replace('new/','J5 / ')+f' · {int(matches[n]):,} matches' for n in names],fontsize=8)
    for i,j in np.ndindex(matrix.shape):
        x=matrix[i,j];ax.text(j,i,'—' if np.isnan(x) else f'{x:.0%}',ha='center',va='center',color='white' if x>.6 else '#162637',fontsize=8.5)
    ax.set_title('Savings at the human quality target across all evaluated seeds');fig.colorbar(im,ax=ax,format=mtick.PercentFormatter(1),label='Saving vs full scan · fixed off-peak token prices')
    fig.savefig(p/'real-payoff.png',dpi=165);plt.close(fig)
    from matplotlib.lines import Line2D
    fig,axs=plt.subplots(2,1,figsize=(9,6),sharex=True,layout='constrained')
    cats={'film':'#346792','organism':'#a05d31','plant':'#527547','toxic':'#9b4d75','threat':'#827038','Banking77':'#625282'}
    goals=[('human P/R','Reference Precision and Recall ≥ 90%'),('human recall + oracle recall certificate','Reference Recall ≥ 90% with an oracle Recall certificate')]
    for ax,(rule,title) in zip(axs,goals):
        for v in f[f.rule==rule].itertuples():
            category=next((k for k in cats if k in v.setting.lower()),'Banking77')
            missing=pd.isna(v.saving)
            ax.scatter(v.matches,-.14 if missing else v.saving,color=cats[category],s=32,marker='x' if missing else 'o',alpha=.86)
        ax.set_xscale('log');ax.axhline(0,linewidth=.7,color='#777');ax.set_ylim(-.22,1.07)
        ax.set_yticks([-.14,0,.25,.50,.75,1.],['No eligible','0%','25%','50%','75%','100%']);ax.set_title(title);ax.grid(axis='x',alpha=.12)
    fig.supylabel('Total cost saved vs Full scan')
    axs[1].set_xlabel('Human matches per table (log scale) · fixed off-peak token prices')
    fig.legend(handles=[Line2D([],[],marker='o',ls='',color=v,label=k) for k,v in cats.items()],loc='outside lower center',ncol=6,fontsize=8)
    fig.savefig(p/'cost-by-matches.png',dpi=165);plt.close(fig)
    grid=OUT/'H1-H2-grid.csv'
    if grid.exists():
        d=pd.concat([pd.read_csv(x) for x in (OUT/'controlled-grid').glob('film-*.csv')],ignore_index=True)
        d=d[d.seed.isin([11,23,37,53])].groupby(['method','budget','prevalence'])[['raw_recall','labels']].mean().reset_index()
        held=pd.concat([pd.read_csv(x) for x in (OUT/'official-test-grid').glob('film-*.csv')],ignore_index=True)
        held=held.groupby(['method','budget','prevalence']).recall.mean().reset_index()
        fig,axs=plt.subplots(2,3,figsize=(13,6),layout='constrained')
        for i,m in enumerate(['S2','S4']):
            for j,title in enumerate(['LR recall on query table','LR recall on unseen rows','fraction of labels saved']):
                if j==1:
                    h=held[held.method==('Random' if m=='S2' else 'Discovery')]
                    sub=h.pivot(index='budget',columns='prevalence',values='recall').sort_index()
                else:
                    sub=d[d.method==m].pivot(index='budget',columns='prevalence',values='raw_recall' if j==0 else 'labels').sort_index()
                a=sub.to_numpy();a=1-a/10000 if j==2 else a
                ax=axs[i,j];ax.imshow(a,aspect='auto',cmap='viridis',vmin=0,vmax=1)
                for (r,c),x in np.ndenumerate(a):ax.text(c,r,f'{x:.0%}',ha='center',va='center',fontsize=7,color='white' if x<.55 else 'black')
                ax.set_xticks(range(len(sub.columns)),[f'{k*100:g}' for k in sub.columns],fontsize=8);ax.set_yticks(range(len(sub.index)),sub.index);ax.set_xlabel('Human prevalence (%)');ax.set_ylabel('Training budget');ax.set_title(m+' · '+title,fontsize=11)
        fig.savefig(p/'controlled-film-heatmap.png',dpi=165);plt.close(fig)
    sc=OUT/'H3-scale.csv'
    if sc.exists():
        s=pd.read_csv(sc);fl=pd.read_csv(OUT/'finite-audit-floor.csv');fig,axs=plt.subplots(1,2,figsize=(9,3.7),sharey=True,layout='constrained')
        for ax,prev in zip(axs,[.001,.01]):
            for m in ['S2','S3','S4','S4-hybrid']:
                v=s[(s.prevalence==prev)&(s.method==m)&(s.budget==1000)].sort_values('n');ax.plot(v.n,v.label_fraction,marker='o',label=m)
            v=fl[fl.prevalence==prev];ax.plot(v.n,v.fraction_table,ls='--',color='black',label='ideal audit alone')
            ax.set_xscale('log');ax.set_ylim(-.02,1.05);ax.yaxis.set_major_formatter(mtick.PercentFormatter(1));ax.set_title(f'{prev:.1%} film');ax.set_xlabel('Rows per table')
        axs[0].set_ylabel('Fraction of rows labeled');axs[-1].legend(fontsize=7);fig.savefig(p/'matches-and-audit.png',dpi=165);plt.close(fig)
if __name__=='__main__':replays();floors();controlled();charts()
