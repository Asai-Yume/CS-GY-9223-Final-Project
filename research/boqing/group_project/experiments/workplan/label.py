"""Paid cache filling only. Replay programs have no network or credential access."""
import argparse
import fcntl
import getpass
import hashlib
import json
import os
import sqlite3
import sys
import threading
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import requests
from datasets import PAID, DESC, CPROMPT, source
from prepare import EXP, OUT, save
from ledger import price
sys.path.insert(0,str(EXP))
import deepseek_smoke as ds

CLARIFICATION=' Classify the literal record provided in the next message, including brief records that refer to other material. Make a binary choice based only on that record. Your complete answer must be one word: yes or no.'
def payload(task,text,clarify=False):
    return {**ds.CONFIG,'messages':[{'role':'system','content':CPROMPT+DESC[task]+(CLARIFICATION if clarify else '')},{'role':'user','content':text}]}
def signature(task,text,clarify=False):
    return hashlib.sha256(json.dumps(payload(task,text,clarify),sort_keys=True,ensure_ascii=False).encode()).hexdigest()
def dbopen():
    db=sqlite3.connect(OUT/'deepseek-workplan.sqlite')
    db.execute('pragma journal_mode=WAL')
    db.execute('create table if not exists attempts (task text, row_id text, hash text, n integer, pred integer, data text, cny real, reserve real, status integer, primary key(task,row_id,n))')
    return db
def run(stage,allowance,workers):
    db=dbopen()
    repairs={}
    if stage=='resolve':
        manifest=OUT/'unanswered-primary-rows.json'
        if manifest.exists():repairs=json.loads(manifest.read_text())
        else:
            expected=json.loads((OUT/'paid-full-protocol.json').read_text())['tasks']
            for row in expected:
                task=row['task']
                assert db.execute('select count(distinct row_id) from attempts where task=?',(task,)).fetchone()[0]==row['pool']
                missing=db.execute("select row_id,max(n),max(case when status=200 and json_extract(data,'$.choices[0].finish_reason') in ('length','stop') then 1 else 0 end) from attempts where task=? group by row_id having max(pred) is null",(task,)).fetchall()
                assert all(n==4 for _,n,_ in missing)
                repairs[task]={rid:bool(nonbinary) for rid,_,nonbinary in missing}
            save(manifest,repairs)
    selections={}; summary=[]
    for i,task in enumerate(PAID):
        ids,_,y=source(task);pick=np.random.default_rng(20261209+i).permutation(len(ids))
        if stage=='pilot':pick=pick[:1000]
        if stage=='resolve':pick=[j for j,rid in enumerate(ids) if rid in repairs[task]]
        selections[task]=pick
        summary.append({'task':task,'pool':len(ids),'selected':len(pick),'hash_ids':ds.digest([ids[j] for j in pick])})
    plan={'stage':stage,'tasks':summary,'endpoint':ds.API,'config':ds.CONFIG,'instructions':CPROMPT,'predicates':{k:DESC[k] for k in PAID},
          'workers':workers,'total_new_workplan_allowance_cny':allowance,'prior_spend_in_cap':True,'retries':'at most two, billed usage retained; stop on authentication, credit or provider rate limit'}
    if stage=='resolve':plan.update(clarification=CLARIFICATION,eligibility='Only rows without a binary answer after four primary attempts. Transport-only failures retain the original prompt.',additional_attempt_limit=2)
    plan_path=OUT/f'paid-{stage}-protocol.json'
    if plan_path.exists():
        original=json.loads(plan_path.read_text())
        assert all(original[k]==v for k,v in plan.items() if k not in ('workers','retries'))
    else:save(plan_path,plan)
    if stage=='dry':
        print(json.dumps(summary),flush=True);return
    if stage=='resolve' and not any(repairs.values()):return
    key=os.environ.get('DEEPSEEK_API_KEY') or getpass.getpass('DeepSeek API key (hidden): ')
    lock=threading.Lock();worker=threading.local()
    known,reserved=db.execute('select coalesce(sum(cny),0),coalesce(sum(reserve),0) from attempts').fetchone()
    budget={'cost':known,'pending_or_unknown':reserved};stop=threading.Event()
    flow={'next':0.,'blocked_until':0.,'rate':110.,'last_limit':0.,'last_increase':time.monotonic()}
    invocation=OUT/('label-invocation-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'.json')
    limit=6 if stage=='resolve' else 4
    save(invocation,dict(stage=stage,workers=workers,start_known_cny=known,unknown_reservations=reserved,allowance=allowance,initial_requests_per_second=110,total_attempt_limit=limit,primary_payload_unchanged=stage!='resolve'))
    def call(item):
        task,rid,txt,h,n,clarify=item;body=payload(task,txt,clarify)
        reserve=(len(json.dumps(body,ensure_ascii=False).encode())+512)*2/1e6+8*8/1e6
        while True:
            with lock:
                if stop.is_set():return None
                now=time.monotonic();ready=max(flow['next'],flow['blocked_until'])
                if now>=ready:
                    flow['next']=now+1/flow['rate'];break
            time.sleep(min(.3,max(.001,ready-now)))
        with lock:
            if stop.is_set(): return None
            if sum(budget.values())+reserve>allowance:
                stop.set();return None
            budget['pending_or_unknown']+=reserve
        if not hasattr(worker,'session'):worker.session=requests.Session()
        raw={};status=0;cost=0.;pred=None;uncertain=reserve
        try:
            res=worker.session.post(ds.API,headers={'Authorization':'Bearer '+key},json=body,timeout=(10,75),allow_redirects=False)
            status=res.status_code
            if status==200:
                raw=res.json()
                if raw.get('usage'):
                    cost=price(raw);uncertain=0
                    try:pred=ds.inspect_response(raw)['prediction']
                    except (ValueError,KeyError):pass
            elif status==429:
                try:delay=float(res.headers.get('Retry-After',10))
                except ValueError:
                    try:delay=parsedate_to_datetime(res.headers['Retry-After']).timestamp()-time.time()
                    except (KeyError,ValueError,TypeError):delay=10
                with lock:
                    now=time.monotonic()
                    if now-flow['last_limit']>3:flow['rate']=max(12.,flow['rate']*.65)
                    flow['last_limit']=now;flow['blocked_until']=max(flow['blocked_until'],now+max(3.,delay))
                raw={'retry_after_seconds':max(3.,delay)}
            elif status in (401,403,402):
                stop.set()
        except (requests.RequestException,ValueError) as e:raw={'error_type':type(e).__name__}
        with lock:
            budget['pending_or_unknown']+=uncertain-reserve;budget['cost']+=cost
        return (task,rid,h,n,pred,json.dumps(raw,ensure_ascii=False),cost,uncertain,status)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for task in PAID:
            ids,texts,_=source(task);pick=selections[task]
            rows=db.execute('select row_id,hash,max(n),max(pred) from attempts where task=? group by row_id',(task,)).fetchall()
            existing={r[0]:r[1:] for r in rows}
            for sweep in range(4):
                for start in range(0,len(pick),512):
                    if stage=='full':
                        # Only buy during the verified low-price window.
                        while True:
                            now=datetime.now(timezone.utc)
                            if now.weekday()>=5 or not (1<=now.hour<4 or 6<=now.hour<10):break
                            time.sleep(15)
                    todo=[]
                    for j in pick[start:start+512]:
                        rid=ids[j];clarify=repairs.get(task,{}).get(rid,False);h=signature(task,texts[j],clarify);old=existing.get(rid)
                        if old:
                            assert old[0]==h or old[0]==signature(task,texts[j],not clarify)
                            if old[2] is not None or old[1]>=limit:continue
                        todo.append((task,rid,texts[j],h,old[1]+1 if old else 1,clarify))
                    if not todo:continue
                    for rec in pool.map(call,todo):
                        if rec is None:continue
                        db.execute('insert into attempts values(?,?,?,?,?,?,?,?,?)',rec)
                        existing[rec[1]]=(rec[2],rec[3],rec[4])
                    db.commit()
                    with lock:
                        now=time.monotonic()
                        if now-max(flow['last_limit'],flow['last_increase'])>120:
                            flow['rate']=min(110.,flow['rate']+5);flow['last_increase']=now
                    if start%10240==0:print(stage,task,start,'known CNY',round(budget['cost'],4),flush=True)
                    if stop.is_set():
                        counts=db.execute('select status,count(*) from attempts group by status').fetchall()
                        print('Stopped at provider response or budget',counts,budget,flush=True);return
            print('Finished',stage,task,'valid',sum(r[2] is not None for r in existing.values()),flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['dry','pilot','full','resolve']);ap.add_argument('--allowance',type=float,required=True);ap.add_argument('--workers',type=int,default=96);a=ap.parse_args()
    with (OUT/'label.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);run(a.stage,a.allowance,a.workers)
