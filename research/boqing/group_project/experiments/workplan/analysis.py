"""Held-out Chung-style checks, toxicity vote strata, and paid-pass reconciliation."""
import argparse
import csv
import json
import math
import sqlite3
from collections import Counter
import numpy as np
from threadpoolctl import threadpool_limits
from datasets import ART,OUT,BANK,INTENTS,PAID,CLASSES,source,source_vectors,bankdata,readcsv,toxicdata,balanced_pool,dbclasses,jl
from replay import SEEDS
from policies import quality
from ledger import csvout
from token_costs import fixed_cost,RATES,PRICE_SOURCE
from prepare import save
from sklearn.linear_model import LogisticRegression

def predictions(task):
    with sqlite3.connect(OUT/'deepseek-workplan.sqlite') as db:
        return {k:(v,c) for k,v,c in db.execute('select row_id,max(pred),sum(cny) from attempts where task=? group by row_id',(task,)) if v is not None}

def film_prompt_overlap(ids,text,gold,fresh):
    old=ART/'dbpedia-scale-10k-50k-p001-v1'
    deployed=json.loads((old/'oracle-config.json').read_text())
    j5=json.loads((OUT/'paid-full-protocol.json').read_text())
    assert deployed['request_config']==j5['config']
    lookup={rid:j for j,rid in enumerate(ids)}
    records=jl(old/'50k/inputs.jsonl');answers=jl(old/'50k/predictions.jsonl')
    assert len(records)==len(answers)==len({r['row_id'] for r in records})==50000
    overlap=[];prior=[]
    for row,answer in zip(records,answers):
        rid=row['row_id'];assert rid==answer['row_id']
        if rid not in lookup:continue
        j=lookup[rid]
        assert row['text']==text[j] and answer['reference_label']==gold[j]
        overlap.append(j);prior.append(answer['prediction'])
    prior=np.asarray(prior);current=fresh[overlap];reference=gold[overlap]
    save(OUT/'film-prompt-overlap.json',dict(n=len(overlap),positive=int(reference.sum()),historical=quality(prior,reference),j5=quality(current,reference),historical_no_j5_yes=int(((prior==0)&(current==1)).sum()),historical_yes_j5_no=int(((prior==1)&(current==0)).sum()),historical_prompt=deployed['system_prompt'],j5_prompt=j5['instructions']+j5['predicates']['film'],shared_request_config=j5['config'],source_tables=['round-one 50k at 1%','J5 150k'],paired_on='identical row ID, record text and reference label',design='retrospective paired comparison of two scan dates'))
def paid():
    from label import signature
    from label import ds
    summary=[];pilot=[];final=[];jobs=[];by_type=[];sensitivity=[]
    manifest=OUT/'unanswered-primary-rows.json'
    repairs=json.loads(manifest.read_text()) if manifest.exists() else {}
    with sqlite3.connect(OUT/'deepseek-workplan.sqlite') as db:
        for k,task in enumerate(PAID):
            ids,text,y=source(task)
            p=np.random.default_rng(20261209+k).permutation(len(ids))[:1000];pilot_ids={ids[j] for j in p}
            stages={'pilot':Counter(),'full-extra':Counter()}
            records=db.execute('select row_id,hash,pred,cny,reserve,status,data,n from attempts where task=?',(task,)).fetchall()
            byid={};fee=0.;unknown=0;u=[0,0,0];responses=set();attempts=Counter();valid=Counter();fingerprints=Counter()
            for rid,h,v,c,res,status,raw,n in records:
                attempts[rid]+=1;fee+=c;raw=json.loads(raw);unknown+=int('usage' not in raw)
                stage_name='pilot' if rid in pilot_ids else 'full-extra'
                if n>4:
                    assert rid in repairs[task]
                    stage_name='resolution'
                stage=stages.setdefault(stage_name,Counter());stage['cny']+=c
                if 'usage' in raw:
                    assert raw['id'] not in responses;responses.add(raw['id']);usage=raw['usage']
                    fingerprints[raw.get('system_fingerprint','unknown')]+=1
                    stage['receipts']+=1
                    for field,col in [('hits','prompt_cache_hit_tokens'),('misses','prompt_cache_miss_tokens'),('output','completion_tokens')]:stage[field]+=usage[col]
                    for j,col in enumerate(['prompt_cache_hit_tokens','prompt_cache_miss_tokens','completion_tokens']):u[j]+=usage[col]
                else:stage['unknown']+=1
                if v is not None:
                    assert raw['model']==ds.CONFIG['model'] and ds.inspect_response(raw)['prediction']==v
                    byid[rid]=(v,h,n);valid[rid]+=1
            assert all(m==1 for m in valid.values())
            sel=np.asarray([j for j,i in enumerate(ids) if i in byid]);vals=np.array([byid[ids[j]][0] for j in sel],np.int8)
            assert all(byid[ids[j]][1]==signature(task,text[j],byid[ids[j]][2]>4 and repairs[task][ids[j]]) for j in sel)
            if all(ids[j] in byid for j in p):
                pilot.append(dict(task=task,n=1000,gold_positive=int(y[p].sum()),**quality(np.array([byid[ids[j]][0] for j in p]),y[p])))
            if len(sel)==len(ids):
                final.append(dict(task=task,n=len(sel),gold_positive=int(y.sum()),**quality(vals,y)))
                primary=np.array([byid[rid][2]<=4 for rid in ids]);missing=~primary
                covered=quality(vals[primary],y[primary]);best=quality(np.where(primary,vals,y),y);worst=quality(np.where(primary,vals,1-y),y)
                sensitivity.append(dict(task=task,rows=len(ids),primary_answered=int(primary.sum()),primary_unanswered=int(missing.sum()),positive_among_unanswered=int(y[missing].sum()),primary_coverage=primary.mean(),answered_precision=covered['precision'],answered_recall=covered['recall'],min_precision=worst['precision'],max_precision=best['precision'],min_recall=worst['recall'],max_recall=best['recall'],resolution_cny=stages.get('resolution',{}).get('cny',0)))
                if task=='film':film_prompt_overlap(ids,text,y,vals)
                if task in ('film','organism'):
                    pool=balanced_pool()
                    assert all(rid==f'dbpedia14/train/{i}' for rid,i in zip(ids,pool))
                    classes=dbclasses()[pool]
                    for i,name in enumerate(CLASSES):
                        include=classes==i
                        by_type.append(dict(task=task,source_class=name,rows=int(include.sum()),reference_yes=int(y[include].sum()),deepseek_yes=int(vals[include].sum()),**quality(vals[include],y[include])))
            summary.append(dict(task=task,who='boqing',model=ds.CONFIG['model'],rows=len(ids),valid=len(byid),attempts=len(records),known_cny=fee,usd_at_7_2=fee/7.2,unknown_usage=unknown,unknown_cny_reserve=sum(r[4] for r in records),hits=u[0],misses=u[1],output=u[2],extra_attempts=sum(n-1 for n in attempts.values()),fingerprints=json.dumps(fingerprints,sort_keys=True),complete=len(ids)==len(byid)))
            for stage,v in stages.items():
                jobs.append(dict(who='boqing',job='J5/'+stage+'/'+task,model=ds.CONFIG['model'],receipts=v['receipts'],cache_hits=v['hits'],cache_misses=v['misses'],output_tokens=v['output'],known_cny=v['cny'],usd_at_7_2=v['cny']/7.2,attempts_without_usage=v['unknown']))
    for entry in summary:
        entry['input_tokens']=entry['hits']+entry['misses']
        entry['standard_offpeak_cny']=fixed_cost(entry['hits'],entry['misses'],entry['output'])
        entry['standard_peak_cny']=2*entry['standard_offpeak_cny']
    csvout(OUT/'new-cost-ledger.csv',summary);csvout(OUT/'pilot-quality.csv',pilot);csvout(OUT/'fullscan-human-quality.csv',final)
    csvout(OUT/'dbpedia-fullscan-by-class.csv',by_type)
    csvout(OUT/'primary-response-sensitivity.csv',sensitivity)
    save(OUT/'paid-summary.json',dict(expected=sum(r['rows'] for r in summary),valid=sum(r['valid'] for r in summary),known_cny=sum(r['known_cny'] for r in summary),standard_offpeak_cny=sum(r['standard_offpeak_cny'] for r in summary),secondary_labels=sum(r['primary_unanswered'] for r in sensitivity),complete=all(r['complete'] for r in summary)))
    missing=Counter(r['job'] for r in readcsv(OUT/'unknown-attempts.csv'))
    prior=[dict(r,attempts_without_usage=missing[r['job']]) for r in readcsv(OUT/'cost-ledger.csv')]
    for entry in prior+jobs:
        hit,miss,out=[int(entry[k]) for k in ('cache_hits','cache_misses','output_tokens')]
        entry.update(input_tokens=hit+miss,standard_offpeak_cny=fixed_cost(hit,miss,out),standard_peak_cny=2*fixed_cost(hit,miss,out))
    csvout(OUT/'combined-cost-ledger.csv',prior+jobs)
    save(OUT/'token-price-model.json',dict(model='deepseek-flash',source=PRICE_SOURCE,rate_card_checked='2026-12-10',currency='CNY',tokens_per_unit=1_000_000,primary_fixed_off_peak=RATES,fixed_peak={k:2*v for k,v in RATES.items()},input_identity='input_tokens = input_cache_hit_tokens + input_cache_miss_tokens',cache_scope='measured provider prompt cache status; distinct from local replay reuse',billing='receipt-time rates and unmetered reservations retained separately',compute='same measured seconds and hourly rate in both token-price schedules',controlled_gold_only='scale and held-out experiments without LLM receipts report label counts and fractions'))
def bank(oracle):
    X,_=source_vectors(INTENTS[0]);src=bankdata();cats=np.array([r['category'] for r in src])
    seen={r['text'].strip().casefold() for r in src[:10003]}
    novel=np.array([r['text'].strip().casefold() not in seen for r in src[10003:]])
    assert novel.sum()==3074
    rows=[];tasks=BANK if oracle=='human' else INTENTS
    for task in tasks:
        g=(cats==task).astype(np.int8)
        if oracle=='deepseek':
            pred=predictions(task)
            ids,_,_=source(task)
            if len(pred)!=len(ids):continue
            y=np.array([pred[i][0] for i in ids]); full=quality(y[10003:],g[10003:])
        else:y=g;full=quality(y[10003:],g[10003:])
        for seed in SEEDS:
            sh=np.random.default_rng(seed).permutation(10003)
            for n in (200,1000):
                i=sh[:n]
                if np.unique(y[i]).size==1:yp=np.full(3080,y[i][0])
                else:
                    m=LogisticRegression(C=10,class_weight='balanced',solver='lbfgs',max_iter=1000).fit(X[i],y[i])
                    yp=m.predict(X[10003:])
                rows.append(dict(task=task,planned_five=task in INTENTS,oracle=oracle,seed=seed,training=n,n_test=3080,positive_test=int(g[10003:].sum()),training_positives=int(y[i].sum()),full_positive_f1=full['f1'],text_disjoint_test_rows=int(novel.sum()),text_disjoint_proxy_f1=quality(yp[novel],g[10003:][novel])['f1'],text_disjoint_full_f1=quality(y[10003:][novel],g[10003:][novel])['f1'],**quality(yp,g[10003:])))
    csvout(OUT/('banking-holdout-'+oracle+'.csv'),rows)
def votes():
    ids,_,g=toxicdata();vote={r['row_id']:r for r in readcsv(ART/'toxic-deep-dive-v1/vote-matches.csv')}
    b={r['row_id']:int(r['B']) for r in readcsv(ART/'toxic-b-scale-v1/observations-all.csv')}
    with sqlite3.connect(OUT/'round1-receipts.sqlite') as db:
        a=dict(db.execute("select row_id,prediction from receipt where job='toxic-conversations-payoff-v1' and prediction is not null"))
    fresh=predictions('toxic'); labels={'A':a,'B':b}
    if len(fresh)==len(ids):labels['J5']={i:v[0] for i,v in fresh.items()}
    bins=[('0',0,0),('(0,.25)',0,.25),('[.25,.5)',.25,.5),('[.5,.75)',.5,.75),('[.75,1]',.75,1.)]
    masks=[[] for _ in bins];ambiguous=0
    for j,i in enumerate(ids):
        r=vote[i]
        if int(r['source_matches'])!=1:ambiguous+=1;continue
        v=float(r['toxicity']);k=0 if v==0 else 1 if v<.25 else 2 if v<.5 else 3 if v<.75 else 4;masks[k].append(j)
    byband=[]
    for name,zz in labels.items():
        assert all(i in zz for i in ids)
        all_z=np.array([zz[i] for i in ids]);total_errors=sum(int((all_z[ix]!=g[ix]).sum()) for ix in masks)
        for (label,lo,hi),ix in zip(bins,masks):
            m=quality(all_z[ix],g[ix]);err=m['fp']+m['fn']
            byband.append(dict(prompt=name,band=label,n=len(ix),human_positive=int(g[ix].sum()),deepseek_positive=int(all_z[ix].sum()),errors=err,error_rate=err/max(len(ix),1),share_all_matched_errors=err/max(total_errors,1),**m))
    assert sum(map(len,masks))==48998 and ambiguous==882
    csvout(OUT/'toxic-vote-bands.csv',byband)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('actions',nargs='+',choices=['paid','bank-human','bank-deepseek','votes']);a=ap.parse_args()
    with threadpool_limits(limits=1):
        for act in a.actions:
            if act=='paid':paid()
            elif act=='votes':votes()
            else:bank(act.split('-')[1])
