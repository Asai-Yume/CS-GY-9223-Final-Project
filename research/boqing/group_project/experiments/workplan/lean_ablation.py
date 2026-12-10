"""Factor the S6 audit change into the bound and the sequence of sample sizes."""
from math import ceil
import numpy as np
from threadpoolctl import threadpool_limits
from datasets import OUT,PAID
from ledger import csvout
from replay import SEEDS,gettable
from policies import Oracle,discover,fit,bound,quality
from token_costs import load_usage,fixed_cost

def run():
    rows=[]
    for name in ['film1/10k','film01/10k','film1/50k','film01/50k','plant/50k','toxicB/natural',*['new/'+t for t in PAID]]:
        X,g,z,c,q,et=gettable(name,'deepseek');N=len(g)
        token_rows=load_usage(name,c);standard=fixed_cost(*token_rows.T)
        for seed in SEEDS:
            o=Oracle(z);_,i,_,_=next(discover(X,o,'nn',seed,q,[1000]));trained=o.observed[i]
            single=np.unique(trained).size<2
            if not single:
                score=fit(X,i,trained);o.buy(np.flatnonzero((o.observed<0)&(score>=.03)),'routing')
            initial=o.observed>=0;K=int(o.observed[initial].sum())
            rejects=np.random.default_rng(np.random.SeedSequence([seed,1000,1])).permutation(np.flatnonzero(~initial));M=len(rejects)
            for rule in ('historical','lean'):
                for schedule in ('fractional','absolute'):
                    timing=([ceil(M*v) for v in [.05,.2,.5,.8,1.]] if schedule=='fractional' else [min(M,v) for v in [500,2000,5000,20000,50000]])
                    timing=list(dict.fromkeys(timing));delta=.0025 if rule=='historical' else .05/len(timing)
                    p=o.copy();v=b=0;passed=False
                    if not single:
                        for u in timing:
                            v+=int(p.buy(rejects[b:u],'audit').sum());b=u
                            upper=bound(M,b,v,delta,True,True)
                            r=(K+(v if rule=='lean' else 0))/max(K+upper,1)
                            if r>=.9:passed=True;break
                    if not passed:p.buy(np.flatnonzero(p.observed<0),'fallback')
                    out=(p.observed==1).astype(np.int8);metric=quality(out,g);paid=p.observed>=0
                    rows.append(dict(setting=name,seed=seed,rule=rule,schedule=schedule,initial_labels=int(initial.sum()),rejected_rows=M,known_positive=K,audit_labels=int((p.phase==2).sum()),fallback_labels=int((p.phase==3).sum()),paid_rows=int(paid.sum()),census=bool(paid.all()),certified=passed,cny=float(c[paid].sum()),api_saving=1-float(c[paid].sum()/c.sum()),precision=metric['precision'],recall=metric['recall']))
                    rows[-1].update(standard_api_cny=float(standard[paid].sum()),standard_api_saving=1-float(standard[paid].sum()/standard.sum()))
    csvout(OUT/'lean-audit-ablation.csv',rows)
if __name__=='__main__':
    with threadpool_limits(limits=1):run()
