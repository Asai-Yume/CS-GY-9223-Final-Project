"""Simulate without-replacement audits at the decision boundary after fixing the proxy."""
from math import ceil
import numpy as np
from scipy.stats import beta
from policies import bound
from prepare import OUT
from ledger import csvout

def invert_many(N,n,obs,alpha,upper,exact):
    values,back=np.unique(obs,return_inverse=True)
    return np.array([bound(N,n,int(k),alpha,upper,exact) for k in values])[back]
def run(mode,K,P,good_pos,M,missed,seed,trials=20000):
    rng=np.random.default_rng(seed);total=P+M
    budgets=([ceil(total*f) for f in [.05,.2,.5,.8,1.]] if mode=='s6' else [min(total,n) for n in [500,2000,5000,20000,50000]])
    budgets=list(dict.fromkeys(budgets));alpha=.05/len(budgets)/(1 if mode=='lean' else 2)
    u=np.zeros(trials,int);v=u.copy();stopped=u.astype(bool);wrong=stopped.copy();used=u.copy();a=b=0
    for t in budgets:
        na=round(t*P/total);nb=t-na
        if na>a:u+=rng.hypergeometric(good_pos-u,P-a-good_pos+u,na-a)
        if nb>b:v+=rng.hypergeometric(missed-v,M-b-missed+v,nb-b)
        a,b=na,nb
        up=invert_many(M,b,v,.0025 if mode=='s6' else alpha,True,mode!='s3')
        if mode=='s6':
            r=K/np.maximum(K+up,1);p=np.full(trials,1.)
        else:
            lower=invert_many(P,a,u,alpha,False,mode!='s3') if P else 0
            low=K+lower+v;r=low/np.maximum(low+up-v,1);p=low/np.maximum(K+P-a+u+v,1)
        true_tp=K+good_pos+v;true_r=true_tp/(K+good_pos+missed);true_p=true_tp/np.maximum(K+P-a+u+v,1)
        stop=(r>=.9)&((mode=='s3')|(p>=.9))&~stopped
        wrong|=stop&((true_r<.9)|((mode!='s3')&(true_p<.9)))
        used[stop]=t;stopped|=stop
    used[~stopped]=total
    nbad=int(wrong.sum())
    return dict(mode=mode,known_positives=K,unbought_proxy_yes=P,true_in_yes=good_pos,unbought_proxy_no=M,true_in_no=missed,trials=trials,false_certifications=nbad,false_rate=nbad/trials,one_sided_95_upper=beta.ppf(.95,nbad+1,trials-nbad),fraction_stopping_before_census=(used<total).mean())
if __name__=='__main__':
    rows=[]
    for i,(K,P,G,M,B) in enumerate([(100,0,0,10000,10),(100,0,0,10000,12),(450,0,0,99500,55),(450,0,0,99500,95),(30,300,180,99700,28),(30,300,290,99700,39)]):
        for mode in (('s3','lean','s6') if P==0 else ('s3',)):
            rows.append(run(mode,K,P,G,M,B,120+i))
    csvout(OUT/'certificate-coverage.csv',rows)
