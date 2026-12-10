"""Run, account and evaluate fixed policies. Human references enter only this evaluator."""
import argparse
import json
import sqlite3
import time
import numpy as np
from threadpoolctl import threadpool_limits
from datasets import EXP,OUT,INTENTS,PAID,source,source_vectors,old_table
from ledger import csvout
from policies import Oracle,PHASE,discover,fit,quality,audit,tar
from token_costs import load_usage,fill_fields,metered,save_metered

SEEDS=(11,23,37,53,71)
VECTOR=np.load(OUT/'query-vectors.npz')
def bench(X,gold,labels,cost,q,embed,setting,oracle,seed,budgets=(200,500,1000),methods=('random','s4','nn','tar'),row_tokens=None):
    n=len(X);rows=[]
    full_tokens=None if row_tokens is None else row_tokens.sum(axis=0)
    def add(name,B,o,out,lr,pre,cert,rl,pl,secs,train_pos,fit_rows,proxy_acc=None):
        counts=np.bincount(o.phase[o.phase>=0],minlength=len(PHASE))
        paid=o.phase>=0; cost_paid=float(cost[paid].sum()); full=float(cost.sum())
        assert sum(counts)==int(paid.sum())
        r=dict(setting=setting,oracle=oracle,n=n,gold_positives=int(gold.sum()),oracle_positives=int(labels.sum()),seed=seed,method=name,budget=B,active_timing=1,calibration_streamed=1,
               fit_rows=fit_rows,training_positives=train_pos,in_sample_accuracy=proxy_acc,certified=cert,recall_lb=rl,precision_lb=pl,
               labels=int(paid.sum()),api_cny=cost_paid,full_api_cny=full,api_saving=1-cost_paid/full,
               local_policy_seconds=secs,cold_embedding_seconds=0 if name=='S1' else embed)
        r.update({key+'_labels':int(v) for key,v in zip(PHASE,counts)})
        r.update({key+'_cny':float(cost[o.phase==i].sum()) for i,key in enumerate(PHASE)})
        if row_tokens is not None:
            groups=o.phase.astype(np.intp)+1
            by_phase=np.stack([np.bincount(groups,weights=col,minlength=len(PHASE)+1)[1:] for col in row_tokens.T],axis=1).astype(np.int64)
            fill_fields(r,by_phase,PHASE,full_tokens)
        for prefix,vec,y in [('final',out,gold),('raw_lr',lr,gold),('pre_audit',pre,gold),('oracle_final',out,labels),('oracle_pre',pre,labels)]:
            r.update({prefix+'_'+k:v for k,v in (quality(vec,y) if vec is not None else {k:None for k in quality(out,gold)}).items()})
        rows.append(r)
    all_o=Oracle(labels);full=all_o.buy(np.arange(n),'review')
    add('S1',0,all_o,full,None,None,False,None,None,0,0,0)
    for mode in (m for m in methods if m!='tar'):
        o=Oracle(labels);points=[max(budgets)] if mode=='nn' else budgets
        for b,i,rnd,discovery_t in discover(X,o,mode,seed,q,points):
            for hybrid in ([False,True] if mode=='s4' else [False]):
                idx=rnd if hybrid else i
                t=time.perf_counter();score=fit(X,idx,o.observed[idx]);fit_t=time.perf_counter()-t
                lr=(score>=.5).astype(np.int8);acc=float(np.mean(lr[idx]==o.observed[idx]));kp=int(o.observed[i].sum())
                names=(['S2','S3','S6-random-lean'] if mode=='random' else (['S4-hybrid'] if hybrid else ['S4'])) if mode!='nn' else ['S6-original','S6-lean']
                for name in names:
                    clock=time.perf_counter();p=o.copy();pre=p.correct(lr);rl=pl=None
                    if name=='S2':
                        passed=acc>=.90
                        if not passed:p.buy(np.flatnonzero(p.observed<0),'fallback')
                        out=p.correct(lr);cert=False
                    else:
                        routed=name.startswith('S6')
                        if routed:
                            if len(np.unique(p.observed[idx]))<2:
                                p.buy(np.flatnonzero(p.observed<0),'fallback')
                                out=p.correct(lr);cert=False
                                secs=discovery_t+fit_t+time.perf_counter()-clock
                                add(name,b,p,out,lr,pre,cert,rl,pl,secs,kp,len(idx),acc);continue
                            verified=np.flatnonzero((score>=.03)&(p.observed<0))
                            p.buy(verified,'routing');pre=p.correct(np.zeros(n,np.int8))
                        out,cert,rl,pl=audit(p,pre,seed,'s6' if name=='S6-original' else ('lean' if routed else 's3'),b)
                    secs=discovery_t+fit_t+time.perf_counter()-clock
                    add(name,b,p,out,lr,pre,cert,rl,pl,secs,kp,len(idx),acc)
    if 'tar' in methods:
        for name,p,out,secs in tar(X,labels,q,seed):
            add(name,0,p,out,None,None,name=='TAR-target',.9 if name=='TAR-target' else None,None,secs,0,0)
    return rows
def gettable(name,oracle,seed=0):
    if '/' in name and not name.startswith('new/'):
        X,g,d,c,q,t=old_table(name)
    else:
        task=name.split('/')[-1];ids,_,g=source(task);X,t=source_vectors(task);q=task
        with sqlite3.connect(OUT/'deepseek-workplan.sqlite') as db:
            records={k:(v,fee) for k,v,fee in db.execute('select row_id,max(pred),sum(cny) from attempts where task=? group by row_id',(task,)) if v is not None}
        if len(records)!=len(ids):raise ValueError(f'{task} has {len(records)} / {len(g)} labels')
        d=np.array([records[i][0] for i in ids],np.int8);c=np.array([records[i][1] for i in ids])
    return X,g,d if oracle=='deepseek' else g,c,VECTOR[q],t
def run(name,oracle,seeds):
    dest=OUT/'replays-v2';dest.mkdir(exist_ok=True)
    files=[dest/(name.replace('/','_')+'-'+oracle+'-'+str(s)+'.csv') for s in seeds]
    if all(metered(f) for f in files):return
    X,g,z,c,q,t=gettable(name,oracle)
    usage=load_usage(name,c)
    for seed,path in zip(seeds,files):
        if metered(path):continue
        before=current(path,require_matched=(oracle=='human' and name.startswith('new/')))
        out=bench(X,g,z,c,q,t,name,oracle,seed,row_tokens=usage)
        for row in out:row['matched_costs']=1
        save_metered(path,out,before)
        print(name,oracle,seed,len(out),'complete',flush=True)
def current(path,require_matched=False):
    if not path.exists():return False
    with path.open() as f:header=f.readline()
    return 'calibration_streamed' in header and (not require_matched or 'matched_costs' in header)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('tables',nargs='+');ap.add_argument('--oracle',nargs='+',default=['human','deepseek']);ap.add_argument('--seeds',nargs='+',type=int,default=SEEDS);a=ap.parse_args()
    with threadpool_limits(limits=1):
        for table in a.tables:
            for oracle in a.oracle:run(table,oracle,a.seeds)
