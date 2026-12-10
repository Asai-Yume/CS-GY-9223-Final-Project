"""Replay fixed 100k/40k rarity tables cut from the same frozen full-scan pool."""
import argparse
from hashlib import sha256
import numpy as np
from threadpoolctl import threadpool_limits
from replay import SEEDS,bench,gettable,current
from controlled import TABLE_SEEDS
from prepare import OUT
from ledger import csvout
from token_costs import load_usage,metered,save_metered

SETTINGS={'film':(100000,(.001,.005,.01,.05,.1)), 'organism':(100000,(.001,.005,.01,.05,.1)),
          'threat':(100000,(.001,.0025)), 'toxic':(40000,(.001,.005,.01,.05))}
def run(task,oracle):
    n,rates=SETTINGS[task]
    dest=OUT/'replays-v2';dest.mkdir(exist_ok=True)
    if all(metered(dest/f'stress-{task}-{rate}-{ts}-{oracle}-{s}.csv') for rate in rates for ts in TABLE_SEEDS for s in SEEDS):return
    X,g,z,c,q,t=gettable('new/'+task,oracle);usage=load_usage('new/'+task,c)
    for rate in rates:
        label=f'controlled/{task}/{rate:g}';positives=round(n*rate)
        for ts in TABLE_SEEDS:
            filenames=[dest/f'stress-{task}-{rate}-{ts}-{oracle}-{s}.csv' for s in SEEDS]
            if all(metered(f) for f in filenames):continue
            rng=np.random.default_rng(ts);ids=rng.permutation(np.r_[rng.choice(np.flatnonzero(g),positives,replace=False),rng.choice(np.flatnonzero(g==0),n-positives,replace=False)])
            h=sha256(ids.astype('<i8').tobytes()).hexdigest();xx=X[ids];yy=g[ids];zz=z[ids];cc=c[ids];used=usage[ids]
            for s,f in zip(SEEDS,filenames):
                if metered(f):continue
                before=current(f,require_matched=(oracle=='human'))
                rows=bench(xx,yy,zz,cc,q,t*n/len(X),label,oracle,s,row_tokens=used)
                for row in rows:row.update(table_seed=ts,index_sha256=h,matched_costs=1)
                save_metered(f,rows,before)
            print(task,oracle,rate,ts,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('oracle',choices=['human','deepseek']);p.add_argument('tasks',nargs='+',choices=list(SETTINGS));a=p.parse_args()
    with threadpool_limits(limits=1):
        for name in a.tasks:run(name,a.oracle)
