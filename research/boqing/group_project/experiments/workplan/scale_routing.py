"""Same H3 tables, paired S6 and TAR costs to compare the certificate construction."""
import argparse
import numpy as np
from threadpoolctl import threadpool_limits
from controlled import TABLE_SEEDS,RUN_SEEDS,table
from datasets import OUT,dbclasses,vector
from replay import bench,VECTOR,current
from ledger import csvout

def run(ts):
    X,et=vector('dbpedia-train');y=dbclasses();dest=OUT/'scale-routing';dest.mkdir(exist_ok=True)
    for n in (10000,50000,100000,250000,500000):
        for rate in (.001,.01):
            path=dest/f'{n}-{rate}-{ts}.csv'
            if current(path):continue
            ids=table(y,(12,),n,rate,ts);E=X[ids];g=(y[ids]==12).astype(np.int8);c=np.full(n,.00018);out=[]
            for seed in RUN_SEEDS[:4]:
                result=bench(E,g,g,c,VECTOR['class-12'],et*n/len(X),'scale-film','human',seed,methods=('nn','tar'))
                for r in result:r.update(table_seed=ts,prevalence=rate)
                out.extend(result)
            csvout(path,out);print(n,rate,ts,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('seed',type=int);a=p.parse_args()
    with threadpool_limits(limits=1):run(a.seed)
