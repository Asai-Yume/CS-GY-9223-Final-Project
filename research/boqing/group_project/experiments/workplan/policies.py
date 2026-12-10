"""Offline policies. A policy can access a label only by buying its row."""
import time
from math import ceil
from functools import lru_cache
import numpy as np
from scipy.stats import hypergeom,beta
from sklearn.linear_model import LogisticRegression
from prepare import EXP
import sys
sys.path.insert(0,str(EXP))
from curation_study import trajectory

PHASE=('training','routing','audit','fallback','target','review')
class Oracle:
    def __init__(self,labels):
        self.__read=lambda i:labels[i].copy()
        self.observed=np.full(len(labels),-1,np.int8)
        self.phase=np.full(len(labels),-1,np.int8)
    def buy(self,idx,phase):
        idx=np.asarray(idx,dtype=int)
        fresh=idx[self.observed[idx]<0]
        self.observed[fresh]=self.__read(fresh)
        self.phase[fresh]=PHASE.index(phase)
        return self.observed[idx].copy()
    def copy(self):
        import copy
        other=copy.copy(self);other.observed=self.observed.copy();other.phase=self.phase.copy();return other
    def buy_one(self,idx,phase):
        if self.observed[idx]<0:
            self.observed[idx]=self.__read(idx)
            self.phase[idx]=PHASE.index(phase)
        return int(self.observed[idx])
    def correct(self,guess):
        known=self.observed>=0
        return np.where(known,self.observed,guess).astype(np.int8)

def fit(X,i,y):
    if not len(y) or np.all(y==y[0]):
        return np.full(len(X),int(y[0]) if len(y) else 0,np.float32)
    m=LogisticRegression(C=10,class_weight='balanced',solver='lbfgs',max_iter=1000)
    m.fit(X[i],y)
    # Keep inference in the embedding dtype to avoid copying large tables to float64.
    logit=X@m.coef_[0].astype(np.float32)+m.intercept_[0]
    return 1/(1+np.exp(-np.clip(logit,-60,60)))
def active_batch(o,scores,perm,amount,first):
    free=o.observed<0
    a=int(round(amount*(.5 if first else .15)))
    random=perm[free[perm]][:a]
    free[random]=False
    candidates=np.flatnonzero(free)
    if len(candidates)>amount-a:
        idx=np.argpartition(-scores[candidates],amount-a-1)[:amount-a] if amount>a else []
        candidates=candidates[idx]
    return np.r_[random,candidates].astype(int),random
def discover(X,o,mode,seed,q,checkpoints):
    rng=np.random.default_rng(seed);perm=rng.permutation(len(X))
    ordered=[];random_ids=[];t=time.perf_counter()
    if mode=='nn':
        i,_=trajectory(X,lambda ids:o.buy(ids,'training'),seed,'nearest_neighbor',None,None,None,budget=max(checkpoints))
        yield max(checkpoints),i,i,time.perf_counter()-t
        return
    scores=X@q if mode=='s4' else None
    elapsed=time.perf_counter()-t
    for b in checkpoints:
        t=time.perf_counter()
        while len(ordered)<b:
            n=min(50,b-len(ordered))
            if mode=='random':
                ids=perm[len(ordered):len(ordered)+n];rnd=ids
            else:
                ids,rnd=active_batch(o,scores,perm,n,not ordered)
            o.buy(ids,'training');ordered.extend(ids.tolist());random_ids.extend(rnd.tolist())
            if mode=='s4' and len(ordered)<max(checkpoints):
                i=np.asarray(ordered);scores=fit(X,i,o.observed[i]) if len(np.unique(o.observed[i]))==2 else scores
        elapsed+=time.perf_counter()-t
        yield b,np.asarray(ordered),np.asarray(random_ids),elapsed

def quality(h,y):
    p=(h==1);g=(y==1);tp=int((p&g).sum());fp=int(p.sum())-tp;fn=int(g.sum())-tp;tn=len(h)-tp-fp-fn
    return {'tp':tp,'fp':fp,'fn':fn,'tn':tn,'precision':tp/max(tp+fp,1),'recall':tp/max(tp+fn,1),'f1':2*tp/max(2*tp+fp+fn,1),'macro_f1':.5*(2*tp/max(2*tp+fp+fn,1)+2*tn/max(2*tn+fp+fn,1))}
@lru_cache(maxsize=100000)
def bound(N,n,k,alpha,upper,exact):
    if n==N:return k
    if n==0:return N if upper else 0
    if not exact:
        if upper:
            u=1. if k==n else beta.ppf(1-alpha,k+1,n-k)
            return min(k+N-n,ceil(N*u))
        l=0. if k==0 else beta.ppf(alpha,k,n-k+1);return max(k,int(np.floor(N*l)))
    lo,hi=k,N-n+k
    while lo<hi:
        mid=(lo+hi+int(upper))//2
        if upper:
            if hypergeom.cdf(k,N,mid,n)>=alpha:lo=mid
            else:hi=mid-1
        else:
            if hypergeom.sf(k-1,N,mid,n)>=alpha:hi=mid
            else:lo=mid+1
    return lo

def audit(o,h,seed,mode,budget=1000):
    """Return the certified output, correcting every reviewed error and counting each row once."""
    paid=o.observed>=0;K=int(o.observed[paid].sum())
    pos=np.flatnonzero((~paid)&(h==1));neg=np.flatnonzero((~paid)&(h==0))
    rng=np.random.default_rng(np.random.SeedSequence([seed,7831]))
    pp=rng.permutation(pos);nn=rng.permutation(neg);P,M=len(pp),len(nn)
    if mode=='s6':
        # Historical exact route verifies every guessed yes, so only rejected rows remain.
        assert P==0
        nn=np.random.default_rng(np.random.SeedSequence([seed,budget,1])).permutation(neg)
    if mode=='lean': assert P==0
    den=P+M
    budgets=([ceil(den*f) for f in (.05,.2,.5,.8,1)] if mode=='s6' else [min(den,b) for b in (500,2000,5000,20000,50000)])
    # Give simultaneous bounds across all scheduled looks and both strata.
    budgets=list(dict.fromkeys(budgets));alpha=.05/len(budgets)/(1 if mode=='lean' else 2)
    a=b=u=v=0;rl=pl=0.
    for total in budgets:
        na=round(total*P/den) if den else 0;nb=total-na
        u+=int(o.buy(pp[a:na],'audit').sum());v+=int(o.buy(nn[b:nb],'audit').sum())
        a,b=na,nb
        if mode=='s6':
            # proxy_pilot.interval's default .005 two-sided interval spends .0025 per tail.
            upper=bound(M,b,v,.0025,True,True)
            pl=1. if K else 0.;rl=K/max(K+upper,1)
            if pl>=.9 and rl>=.9:return o.correct(h),True,rl,pl
            continue
        lower=bound(P,a,u,alpha,False,mode!='s3') if P else 0
        upper=bound(M,b,v,alpha,True,mode!='s3') if M else 0
        tp_lo=K+lower+v;miss_hi=upper-v;output_size=K+P-a+u+v
        rl=tp_lo/max(tp_lo+miss_hi,1);pl=tp_lo/max(output_size,1)
        if rl>=.9 and (mode=='s3' or pl>=.9):
            return o.correct(h),True,rl,pl
    o.buy(np.flatnonzero(o.observed<0),'fallback')
    return o.correct(h),False,rl,pl

def tar(X,labels,q,seed):
    """A blinded CAL ranking shared by the heuristic and target-set stopping rules."""
    calibration_start=time.perf_counter()
    n=len(X);rng=np.random.default_rng(np.random.SeedSequence([seed,10397]))
    cert=Oracle(labels);cal=rng.permutation(n)
    # The CAL model cannot see the calibration sample or its labels.
    end=0;targets=set()
    for idx in cal:
        end+=1
        if cert.buy_one(idx,'target'):
            targets.add(int(idx))
            if len(targets)==29:break
    calibration_seconds=time.perf_counter()-calibration_start
    elapsed0=time.perf_counter()
    h=Oracle(labels);rank=Oracle(labels);perm=np.random.default_rng(seed).permutation(n)
    s=X@q;order=[];noblanks=0;stop1=False;stop2=end==n;timing=[0.,calibration_seconds]
    while (not stop1 or not stop2) and len(order)<n:
        count=min(50,n-len(order));ids,_=active_batch(rank,s,perm,count,not order)
        a=rank.buy(ids,'review');order.extend(ids.tolist())
        if not stop1:
            h.buy(ids,'review');noblanks=noblanks+1 if not a.any() else 0
            stop1=(len(order)>=200 and noblanks>=3) or len(order)==n
            timing[0]=time.perf_counter()-elapsed0
        if not stop2:
            cert.buy(ids,'review');targets.difference_update(ids.tolist());stop2=not targets
            timing[1]=calibration_seconds+time.perf_counter()-elapsed0
        # Full feedback every batch through 1,000; subsequently refresh at 2k, 4k, ... .
        used=len(order)
        if (used<=1000 or used in (2000,4000,8000,16000,32000,64000,128000,256000)) and np.unique(rank.observed[order]).size==2:
            t=np.asarray(order);s=fit(X,t,rank.observed[t])
    return [(name,o,(o.observed==1).astype(np.int8),seconds) for name,o,seconds in [('TAR-heuristic',h,timing[0]),('TAR-target',cert,timing[1])]]
