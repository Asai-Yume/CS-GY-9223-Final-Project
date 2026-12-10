"""Reconcile locally retained round-one receipts, counting each response ID once."""
import csv
import json
import sqlite3
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from prepare import EXP, OUT, save

def price(resp):
    t = datetime.fromtimestamp(resp['created'], timezone.utc)
    u = resp['usage']
    peak = t.weekday()<5 and (1<=t.hour<4 or 6<=t.hour<10)
    return (u['prompt_cache_hit_tokens']*.02+u['prompt_cache_miss_tokens']+4*u['completion_tokens'])*(1+int(peak))/1e6

def extract(obj):
    if isinstance(obj,dict):
        if 'id' in obj and 'usage' in obj and 'created' in obj:
            yield obj
        else:
            for value in obj.values(): yield from extract(value)
    elif isinstance(obj,list):
        for value in obj: yield from extract(value)

def csvout(path,rows):
    rows=list(rows)
    if not rows: return
    with path.with_suffix('.tmp').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    path.with_suffix('.tmp').replace(path)

def main():
    root=EXP/'artifacts'
    groups=sorted(set([*root.glob('*/cache'),*root.glob('*/*/cache'),*root.glob('*/attempts')]))
    OUT.mkdir(parents=True,exist_ok=True)
    db=sqlite3.connect(OUT/'round1-receipts.sqlite');db.execute('PRAGMA journal_mode=WAL')
    db.execute('create table if not exists receipt (id text primary key, job text, row_id text, arm text, prediction integer, request_hash text, model text, hit integer, miss integer, output integer, cny real, source text)')
    unknown=[]; duplicates=0
    for group in groups:
        job=str(group.parent.relative_to(root)); counts=Counter()
        for f in group.rglob('*.json'):
            r=json.loads(f.read_text());raws=list(extract(r))
            if not raws:
                unknown.append({'job':job,'row_id':r.get('row_id'),'file':str(f.relative_to(EXP)),'status':r.get('http_status',r.get('error_type','missing usage'))});continue
            for resp in raws:
                u=resp['usage']; assert u['prompt_cache_hit_tokens']+u['prompt_cache_miss_tokens']==u['prompt_tokens']
                choices=resp.get('choices') or [{}]; choice=choices[0]
                msg=choice.get('message',{});answer=(msg.get('content') or '').strip().lower()
                valid=answer in ('yes','no') and choice.get('finish_reason')=='stop' and not msg.get('reasoning_content')
                pred=int(answer=='yes') if valid else None
                record=(resp['id'],job,r.get('row_id'),r.get('arm'),pred,r.get('request_hash'),resp['model'],u['prompt_cache_hit_tokens'],u['prompt_cache_miss_tokens'],u['completion_tokens'],price(resp),str(f.relative_to(EXP)))
                cur=db.execute('insert or ignore into receipt values(?,?,?,?,?,?,?,?,?,?,?,?)',record)
                duplicates+=int(cur.rowcount==0);counts['receipts']+=1
        db.commit();print(job,dict(counts),flush=True)
    # A few legacy scans saved transport failures outside cache or in their invocation ledger.
    for f in sorted(root.glob('*/live-invocation*.json'))+sorted(root.glob('*/*/live-invocation*.json')):
        obj=json.loads(f.read_text())
        for rec in obj.get('failures',[]) if isinstance(obj.get('failures'),list) else []:
            if isinstance(rec,dict):
                unknown.append({'job':str(f.parent.relative_to(root)),'row_id':rec.get('row_id'),'file':str(f.relative_to(EXP)),'status':rec.get('error_type',rec.get('status','failure in invocation log'))})
    for folder in sorted(root.glob('*/errors'))+sorted(root.glob('*/*/errors')):
        for f in sorted(folder.glob('*.json')):
            rec=json.loads(f.read_text())
            if not list(extract(rec)):
                unknown.append({'job':str(folder.parent.relative_to(root)),'row_id':rec.get('row_id'),'file':str(f.relative_to(EXP)),'status':rec.get('http_status') or rec.get('error_type','unreported')})
    db.row_factory=sqlite3.Row
    rows=[dict(r) for r in db.execute("""select 'boqing' who,job,model,count(*) receipts,sum(hit) cache_hits,sum(miss) cache_misses,sum(output) output_tokens,sum(cny) known_cny,sum(cny)/7.2 usd_at_7_2 from receipt group by job,model order by job""")]
    csvout(OUT/'cost-ledger.csv',rows);csvout(OUT/'unknown-attempts.csv',unknown)
    save(OUT/'ledger-summary.json',dict(receipts=sum(r['receipts'] for r in rows),known_cny=sum(r['known_cny'] for r in rows),unknown_records=len(unknown),fx_scenario=7.2,invoice_fx=None,duplicates_seen_or_previously_indexed=duplicates))
if __name__=='__main__': main()
