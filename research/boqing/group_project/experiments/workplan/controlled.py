"""Controlled H1--H3 study. Gold defines the benchmark; only Oracle.buy reveals labels."""
import argparse
import hashlib
import json
from itertools import combinations
from pathlib import Path
import time
import numpy as np
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits
from datasets import EXP,OUT,CLASSES,dbclasses,vector
from prepare import save
from policies import Oracle,discover,fit,quality,audit
from replay import VECTOR
from ledger import csvout

TABLE_SEEDS=(101,211,307,409,503)
RUN_SEEDS=(11,23,37,53,71,89,101,113,127,139,151,167,179,191,211,229,239,251,269,281)
RATES=(.001,.0025,.005,.01,.025,.05,.1,.2)
def design_mask(y):
    rng=np.random.default_rng(31012);mask=np.zeros(len(y),bool)
    for k in range(14):
        mask[rng.choice(np.flatnonzero(y==k),1000,replace=False)]=True
    return mask
def groups():
    Y=np.array(pq.read_table(EXP/'data/dbpedia-test.parquet',columns=['label'])['label'])
    E,_=vector('dbpedia-test')
    design=design_mask(Y)
    ctr=np.stack([np.mean(E[design&(Y==k)],axis=0) for k in range(14)]);ctr/=np.linalg.norm(ctr,axis=1,keepdims=True)
    sim=ctr@ctr.T;out={'film':(12,)}
    for n in (3,5,7):
        def distance(g):return np.mean([sim[i,j] for i,j in combinations(g,2)])
        choices=list(combinations(range(14),n))
        out['close'+str(n)]=max(choices,key=distance);out['far'+str(n)]=min(choices,key=distance)
    return out
def table(y,group,n,rate,seed):
    rng=np.random.default_rng(seed);npos=round(n*rate);base,extra=divmod(npos,len(group))
    plus=np.concatenate([rng.choice(np.flatnonzero(y==k),base+(i<extra),replace=False) for i,k in enumerate(group)])
    other=np.flatnonzero(~np.isin(y,group))
    if len(other)<n-npos:return None
    minus=rng.choice(other,n-npos,replace=False);return rng.permutation(np.r_[plus,minus])
def purity(X,ids,z):
    pos=np.flatnonzero(z==1)
    if not len(pos):return 0.
    sim=X[ids[pos]]@X[ids].T;sim[np.arange(len(pos)),pos]=-np.inf
    closest=np.argpartition(-sim,4,axis=1)[:,:5]
    return float(z[closest].mean())
def point(X,y,cls,q,em,meta,seed,modes):
    rows=[]
    for mode in modes:
        o=Oracle(y)
        for b,idx,rnd,ts in discover(X,o,mode,seed,q,(200,500,1000)):
            for hybrid in ([False,True] if mode=='s4' else [False]):
                chosen=rnd if hybrid else idx
                clock=time.perf_counter();scores=fit(X,chosen,o.observed[chosen]);raw=(scores>=.5).astype(np.int8)
                ft=time.perf_counter()-clock
                pre=o.correct(raw);qpre=quality(pre,y);qr=quality(raw,y)
                for name in (['S2','S3'] if mode=='random' else (['S4-hybrid'] if hybrid else ['S4'])):
                    p=o.copy();clock=time.perf_counter();cert=False;lb=None;acc=float(np.mean(raw[chosen]==p.observed[chosen]))
                    if name=='S2':
                        accepted=acc>=.9
                        if not accepted:p.buy(np.flatnonzero(p.observed<0),'fallback')
                        result=p.correct(raw)
                    else:
                        result,accepted,lb,_=audit(p,pre,seed,'s3',b);cert=accepted
                    runtime=ts+ft+time.perf_counter()-clock
                    met=quality(result,y);lab=int((p.phase>=0).sum());pos=int(o.observed[idx].sum());nz=int((o.observed[chosen]==1).sum())
                    decision=pre.copy()
                    assessed=p.phase==2
                    decision[assessed]=p.observed[assessed]
                    decision_quality=quality(decision,y)
                    good=decision_quality['recall']>=.9
                    rows.append(dict(**meta,seed=seed,method=name,budget=b,active_timing=1,positives_found=pos,
                         discovery_recall=pos/int(y.sum()),fit_rows=len(chosen),fit_positives=nz,
                         positives_per_subtype=nz/meta['subtypes'],observed_subtypes=len(np.unique(cls[chosen][o.observed[chosen]==1])),
                         knn_purity=purity(X,chosen,o.observed[chosen]) if name=='S2' else None,
                         raw_precision=qr['precision'],raw_recall=qr['recall'],pre_precision=qpre['precision'],pre_recall=qpre['recall'],
                         decision_precision=decision_quality['precision'],decision_recall=decision_quality['recall'],
                         final_precision=met['precision'],final_recall=met['recall'],accepted=bool(accepted),certified=bool(cert),
                         false_accept=bool(accepted and not good),false_reject=bool(not accepted and good),recall_lb=lb,
                         labels=lab,audit_labels=int((p.phase==2).sum()),fallback_labels=int((p.phase==3).sum()),
                         embedding_seconds=em,policy_seconds=runtime,cost_cny_scenario=lab*.00018))
    return rows
def main(part,seed_index):
    gy=dbclasses();X,t=vector('dbpedia-train');defs=groups() if part=='grid' else {'film':(12,)};dest=OUT/('controlled-'+part);dest.mkdir(exist_ok=True)
    if part=='grid':cells=[(label,10000,rate) for label in defs for rate in RATES]
    else:cells=[('film',n,p) for n in (10000,50000,100000,250000,500000) for p in (.001,.01)]
    ts=TABLE_SEEDS[seed_index]
    for label,n,p in cells:
        path=dest/f'{label}-{n}-{p}-{ts}.csv'
        if path.exists():
            with path.open() as saved:
                header=saved.readline()
                if 'active_timing' in header and (part=='scale' or 'design_rows' in header):continue
        g=defs[label];idx=table(gy,g,n,p,ts); cls=gy[idx]; y=np.isin(cls,g).astype(np.int8);E=X[idx];q=np.mean([VECTOR['class-'+str(k)] for k in g],axis=0);q/=np.linalg.norm(q)
        meta=dict(group=label,classes='|'.join(map(str,g)),subtypes=len(g),n=n,prevalence=p,matches=int(y.sum()),table_seed=ts,table_hash=hashlib.sha256(idx.astype('<i8').tobytes()).hexdigest(),design_rows=14000 if part=='grid' else 0)
        rows=[]
        for i,seed in enumerate(RUN_SEEDS):
            rows.extend(point(E,y,cls,q,t*n/len(X),meta,seed,('random','s4') if i<4 else ('random',)))
        csvout(path,rows);print(part,label,n,p,ts,flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('part',choices=['grid','scale']);ap.add_argument('seed_index',type=int);args=ap.parse_args()
    with threadpool_limits(limits=1):main(args.part,args.seed_index)
