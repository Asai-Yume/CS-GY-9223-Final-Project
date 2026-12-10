"""Measure standalone LR on 56k official test rows, disjoint from training and task design."""
import sys
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
from controlled import groups,table,TABLE_SEEDS,RUN_SEEDS,RATES,design_mask
from datasets import EXP,OUT,vector,dbclasses
from replay import VECTOR
from policies import Oracle,discover
from ledger import csvout

def main(ts):
    gy=dbclasses();X,_=vector('dbpedia-train');T,_=vector('dbpedia-test')
    ty=np.array(pq.read_table(EXP/'data/dbpedia-test.parquet',columns=['label'])['label'])
    heldout=~design_mask(ty);T=T[heldout];ty=ty[heldout]
    dest=OUT/'official-test-grid';dest.mkdir(exist_ok=True)
    for group,src in groups().items():
        g=np.isin(ty,src);yp_count=int(g.sum());yn_count=len(g)-yp_count
        q=np.mean([VECTOR['class-'+str(k)] for k in src],axis=0);q/=np.linalg.norm(q)
        for rate in RATES:
            path=dest/f'{group}-{rate}-{ts}.csv'
            if path.exists():
                with path.open() as saved:
                    if 'design_rows' in saved.readline():continue
            ids=table(gy,src,10000,rate,ts);E=X[ids];y=np.isin(gy[ids],src).astype(np.int8);rows=[]
            for seed in RUN_SEEDS[:4]:
                for mode in ('random','s4'):
                    o=Oracle(y)
                    for b,i,rnd,_ in discover(E,o,mode,seed,q,(200,500,1000)):
                        matched=25+8*((b-50)//50)
                        selections=([('Random',i),('Random-fit-count-match',i[:matched])] if mode=='random' else [('Discovery',i),('Hybrid',rnd)])
                        for name,sel in selections:
                            observed=o.observed[sel];k=int(observed.sum())
                            if k in (0,len(sel)):pred=np.full(len(T),k!=0)
                            else:
                                m=LogisticRegression(C=10,class_weight='balanced',solver='lbfgs',max_iter=1000).fit(E[sel],observed)
                                pred=(T@m.coef_[0].astype('f')+m.intercept_[0])>=0
                            tp=int(np.count_nonzero(pred&g));fp=int(np.count_nonzero(pred&~g))
                            tpr=tp/yp_count;fpr=fp/yn_count;precision=rate*tpr/max(rate*tpr+(1-rate)*fpr,1e-16)
                            rows.append(dict(group=group,prevalence=rate,table_seed=ts,run_seed=seed,budget=b,method=name,train_rows=len(sel),train_positive=k,heldout_rows=len(T),design_rows=14000,reference_positive=yp_count,tp=tp,fp=fp,recall=tpr,fpr=fpr,precision_at_table_prevalence=precision))
            csvout(path,rows)
if __name__=='__main__':
    with threadpool_limits(limits=1):main(int(sys.argv[1]))
