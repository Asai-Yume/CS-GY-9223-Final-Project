"""Contract and reference checks for the replay and the two finite-population certificates."""
import csv
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from itertools import combinations
from math import comb
import unittest
from unittest.mock import Mock,patch
import numpy as np
from scipy.stats import hypergeom
from datasets import ART,OUT
from policies import Oracle,audit,bound,quality,tar
from replay import bench

class ReplayChecks(unittest.TestCase):
    def test_fixed_token_cost_ignores_request_time(self):
        from token_costs import fixed_cost
        rng=np.random.default_rng(19);X=rng.normal(size=(400,5)).astype('f');y=(X[:,0]>.4).astype(np.int8)
        tokens=np.column_stack((np.arange(len(y))%7,np.arange(len(y))%21+10,np.ones(len(y),int)))
        fixed=fixed_cost(*tokens.T);mixed=fixed*np.where(np.arange(len(y))%2==0,2,1)
        opts=dict(budgets=(50,),methods=('random',),row_tokens=tokens)
        def run(cost):return bench(X,y,y,cost,X[0],0,'fixture','human',17,**opts)
        original=run(fixed);replayed=run(mixed)
        for a,b in zip(original,replayed):
            self.assertEqual(a['standard_api_cny'],b['standard_api_cny'])
            self.assertEqual(b['input_tokens'],b['input_cache_hit_tokens']+b['input_cache_miss_tokens'])
            self.assertEqual(a['labels'],b['labels'])
        self.assertAlmostEqual(replayed[0]['standard_api_cny'],fixed.sum())
        self.assertGreater(replayed[0]['api_cny'],replayed[0]['standard_api_cny'])

    def test_resolve_only_unanswered_and_charge_once_on_resume(self):
        import label
        ids=['answered','missing'];texts=['A short record.','Read below.']
        response={'id':'fake-response','created':1000,'model':label.ds.CONFIG['model'],'choices':[{'finish_reason':'stop','message':{'content':'no'}}],
                  'usage':{'prompt_cache_hit_tokens':0,'prompt_cache_miss_tokens':10,'completion_tokens':1,'prompt_tokens':10,'total_tokens':11}}
        with TemporaryDirectory() as temp,patch.object(label,'OUT',Path(temp)),patch.object(label,'PAID',('toxic',)),patch.object(label,'source',return_value=(ids,texts,np.zeros(2))),patch.dict(os.environ,{'DEEPSEEK_API_KEY':'offline-test-token'}):
            (Path(temp)/'paid-full-protocol.json').write_text(json.dumps({'tasks':[{'task':'toxic','pool':2}]}))
            with label.dbopen() as db:
                db.execute('insert into attempts values(?,?,?,?,?,?,?,?,?)',('toxic',ids[0],label.signature('toxic',texts[0]),1,0,'{}',.001,0,200))
                for n in range(1,5):
                    db.execute('insert into attempts values(?,?,?,?,?,?,?,?,?)',('toxic',ids[1],label.signature('toxic',texts[1]),n,None,'{"choices":[{"finish_reason":"length"}]}',.001,0,200))
            with patch.object(label.requests.Session,'post',return_value=Mock(status_code=200,json=lambda:response)) as post:
                label.run('resolve',90,1);label.run('resolve',90,1)
                self.assertEqual(post.call_count,1)
                self.assertEqual(post.call_args.kwargs['json'],label.payload('toxic',texts[1],True))
            with label.dbopen() as db:
                row=db.execute('select hash,pred,cny from attempts where row_id=? and n=5',(ids[1],)).fetchone()
                self.assertEqual(row,(label.signature('toxic',texts[1],True),0,label.price(response)))
                self.assertEqual(db.execute('select count(*),count(pred) from attempts').fetchone(),(6,2))
    def test_repeated_labels_cost_once_and_first_phase_wins(self):
        o=Oracle(np.array([1,0,1],np.int8));self.assertTrue(np.array_equal(o.buy([0,0,1],'training'),[1,1,0]))
        o.buy([1,2],'audit');self.assertEqual(o.phase.tolist(),[0,0,2])
        copy=o.copy();copy.observed[0]=0;self.assertEqual(o.observed[0],1)
    def test_exact_upper_matches_enumeration(self):
        for N in range(2,16):
            for n in range(N+1):
                for x in range(n+1):
                    feasible=[K for K in range(x,N-n+x+1) if hypergeom.cdf(x,N,K,n)>=.025]
                    self.assertEqual(bound(N,n,x,.025,True,True),max(feasible))
    def test_certified_audit_only_reads_via_oracle(self):
        labels=np.array([1]*40+[0]*120,np.int8);h=np.zeros(len(labels),np.int8)
        o=Oracle(labels);o.buy(np.arange(40),'routing')
        out,passed,rl,pl=audit(o,h,11,'lean');self.assertTrue(passed)
        self.assertTrue(np.array_equal(out,labels));self.assertGreaterEqual(rl,.9);self.assertEqual(pl,1)
    def test_eval_labels_cannot_change_policy_or_cost(self):
        rng=np.random.default_rng(812);X=rng.normal(size=(1200,12)).astype('f');X/=np.linalg.norm(X,axis=1,keepdims=True)
        y=(X[:,0]>.25).astype(np.int8);c=np.linspace(.01,.02,len(y));q=X[0];kw={'methods':('random','s4','nn','tar')}
        a=bench(X,y,y,c,q,1.,'fixture','frozen',11,**kw);b=bench(X,1-y,y,c,q,1.,'fixture','frozen',11,**kw)
        for u,v in zip(a,b):
            self.assertEqual((u['method'],u['labels'],u['api_cny'],u['oracle_final_tp']),(v['method'],v['labels'],v['api_cny'],v['oracle_final_tp']))
            self.assertAlmostEqual(sum(u[k+'_cny'] for k in ('training','routing','audit','fallback','target','review')),u['api_cny'])
            self.assertLessEqual(u['labels'],len(y))
    def test_target_risk_and_census_with_fewer_than_29(self):
        self.assertLess(.9**29,.05);self.assertGreater(.9**28,.05)
        rng=np.random.default_rng(30);X=rng.normal(size=(280,8)).astype('f');y=np.zeros(280,np.int8);y[:20]=1
        _,(_,o,h,_)=tar(X,y,X[0],17);self.assertTrue(np.array_equal(h,y));self.assertTrue(np.all(o.phase>=0))
    def test_round_one_port_matches_raw_primary_runs(self):
        d=ART/'dbpedia-scale-10k-50k-p001-v1/10k'
        with (d/'policy-runs.csv').open(encoding='utf-8-sig') as f:
            old=[r for r in csv.DictReader(f) if r['method']=='nearest_neighbor' and r['execution']=='score_routing' and r['audit_replicate']=='-1']
        self.assertEqual(len(old),5)
        for prev in old:
            with (OUT/'replays-v2'/f"film1_10k-deepseek-{prev['model_seed']}.csv").open() as f:new=next(r for r in csv.DictReader(f) if r['method']=='S6-original')
            self.assertEqual(int(prev['unique_oracle_labels']),int(new['labels']))
            self.assertAlmostEqual(float(prev['api_cost_cny']),float(new['api_cny']))
            for metric in ('tp','fp','fn','tn'):
                self.assertEqual(int(prev['final_reference_'+metric]),int(new['final_'+metric]))
if __name__=='__main__':unittest.main()
