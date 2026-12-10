"""J4c analogues, held-out LR, risk bounds and evidence that the four fixes matter."""
import pandas as pd
import numpy as np
import json
from sklearn.metrics import roc_auc_score
from prepare import OUT
from ledger import csvout

def run():
    d=pd.concat([pd.read_csv(p) for p in (OUT/'controlled-grid').glob('*.csv')],ignore_index=True)
    d=d[d.budget==1000].copy()
    d['good']=d.decision_recall>=.9
    rows=[]
    scale=pd.concat([pd.read_csv(p) for p in (OUT/'controlled-scale').glob('*.csv')],ignore_index=True)
    for scope,data in [('10k subtype grid',d),('10k to 500k size sweep',scale[scale.budget==1000])]:
        for m,s in data.groupby('method'):
            good=s.decision_recall>=.9;bad=~good;accept=s.accepted
            rows.append(dict(scope=scope,method=m,runs=len(s),good=int(good.sum()),bad=int(bad.sum()),false_reject=int((good&~accept).sum()),false_reject_given_good=(good&~accept).sum()/max(good.sum(),1),false_accept=int((bad&accept).sum()),false_accept_given_bad=(bad&accept).sum()/max(bad.sum(),1),accepted_after_census=int((accept&(s.labels==s.n)).sum())))
    csvout(OUT/'J4c-acceptance.csv',rows)
    # Distinguish proxy-on-the-remaining rows from the union returned to the user.
    s=d[d.method=='S4'].copy();s['residual_true']=s.matches-s.positives_found
    s['residual_hit']=np.rint(s.pre_recall*s.matches).astype(int)-s.positives_found
    parts=[]
    for rate,grp in s.groupby('prevalence'):
        parts.append(dict(prevalence=rate,runs=len(grp),found=grp.positives_found.sum(),total=grp.matches.sum(),discovery_recall=grp.positives_found.sum()/grp.matches.sum(),residual_true=int(grp.residual_true.sum()),residual_hit=int(grp.residual_hit.sum()),residual_micro_recall=grp.residual_hit.sum()/max(grp.residual_true.sum(),1),overall_pre_audit_recall=grp.pre_recall.mean(),zero_remaining_positive_runs=int((grp.residual_true==0).sum())))
    csvout(OUT/'J4c-discovery-vs-residual.csv',parts)
    s=d[d.method=='S2'].copy();s['success']=s.raw_recall>=.9;s['bin']=pd.cut(s.fit_positives,[-1,2,10,20,50,100000],labels=['0–2','3–10','11–20','21–50','51+'])
    auc=[]
    for b,grp in s.groupby('bin',observed=True):
        score=roc_auc_score(grp.success,grp.knn_purity) if grp.success.nunique()==2 else None
        auc.append(dict(positives_bin=b,n=len(grp),successes=grp.success.sum(),auc_predicting_success=score,auc_predicting_failure_with_same_score=None if score is None else 1-score))
    csvout(OUT/'J4c-auc-direction.csv',auc)
    h=pd.concat([pd.read_csv(p) for p in (OUT/'official-test-grid').glob('*.csv')],ignore_index=True)
    h.groupby(['prevalence','method','budget'])[['recall','fpr','precision_at_table_prevalence','train_positive']].mean().reset_index().to_csv(OUT/'H2-official-test.csv',index=False)
    s2=pd.read_csv(OUT/'H2-labels-to-target.csv')
    s2.groupby(['prevalence','method','output']).agg(paired_runs=('reached','size'),reached_fraction=('reached','mean'),median_budget_when_reached=('first_budget','median')).reset_index().to_csv(OUT/'H2-checkpoint-summary.csv',index=False)
    rr=list((OUT/'scale-routing').glob('*.csv'))
    if rr:
        ext=pd.concat([pd.read_csv(p) for p in rr],ignore_index=True);ext['fraction']=ext.labels/ext.n
        ext.groupby(['n','prevalence','method'])[['fraction','labels','audit_labels','routing_labels','target_labels','review_labels','final_precision','final_recall','certified','api_saving','local_policy_seconds','cold_embedding_seconds']].mean().reset_index().to_csv(OUT/'H3-routing-tar.csv',index=False)
if __name__=='__main__':
    run()
    status=OUT/'paid-summary.json'
    if status.exists() and json.loads(status.read_text())['complete']:
        from lean_ablation import run as compare_certificates
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=1):compare_certificates()
