"""Reprice measured DeepSeek tokens while preserving their cache status and billed fees."""
import csv
import sqlite3
import numpy as np
from datasets import ART,OUT,source,toxicdata,jl
from ledger import csvout

BUCKETS=('input_cache_hit_tokens','input_cache_miss_tokens','output_tokens')
RATES={'input_cache_hit_tokens':.02,'input_cache_miss_tokens':1.,'output_tokens':4.}
PRICE_SOURCE='https://api-docs.deepseek.com/zh-cn/quick_start/pricing/'

def fixed_cost(hit,miss,output):
    return (.02*hit+miss+4*output)/1_000_000

def load_usage(name,observed_fees):
    if name.startswith('new/'):
        task=name.split('/',1)[1];ids,_,_=source(task)
        with sqlite3.connect(OUT/'deepseek-workplan.sqlite') as db:
            rows=db.execute("""select row_id,sum(json_extract(data,'$.usage.prompt_cache_hit_tokens')),sum(json_extract(data,'$.usage.prompt_cache_miss_tokens')),sum(json_extract(data,'$.usage.completion_tokens')),sum(cny) from attempts where task=? and json_type(data,'$.usage')='object' group by row_id""",(task,)).fetchall()
    else:
        task,size=name.split('/')
        with sqlite3.connect(OUT/'round1-receipts.sqlite') as db:
            if task.startswith('film'):
                folder='dbpedia-scale-10k-50k-p001-v1' if task=='film1' else 'dbpedia-rarity-10k-50k-p0001-v1'
                ids=[r['request_id'] for r in jl(ART/folder/size/'predictions.jsonl')]
                rows=db.execute("select id,hit,miss,output,cny from receipt where job in ('dbpedia-scale-10k-50k-p001-v1/50k','dbpedia-rarity-10k-50k-p0001-v1')").fetchall()
            elif task=='plant':
                ids=[r['row_id'] for r in jl(ART/'dbpedia-plant-preparation-v1/p1pct'/size/'reference-labels.jsonl')]
                rows=db.execute("select row_id,sum(hit),sum(miss),sum(output),sum(cny) from receipt where job='dbpedia-plant-payoff-v1' group by row_id").fetchall()
            else:
                assert task=='toxicB';ids,_,_=toxicdata()
                rows=db.execute("select row_id,sum(hit),sum(miss),sum(output),sum(cny) from receipt where job='toxic-b-scale-v1' or (job='toxic-prompt-ab-v1' and arm='B') group by row_id").fetchall()
    lookup={r[0]:r[1:] for r in rows}
    aligned=np.array([lookup[k] for k in ids]);usage=aligned[:,:3].astype(np.int64)
    assert (usage>=0).all() and np.array_equal(aligned[:,:3],usage)
    assert np.allclose(aligned[:,3],observed_fees,rtol=0,atol=1e-11),(name,'receipt alignment')
    return usage

def fill_fields(row,by_phase,phases,full):
    totals=by_phase.sum(axis=0)
    for prefix,counts in [('',totals),('full_',full)]:
        row.update({prefix+k:int(v) for k,v in zip(BUCKETS,counts)})
        row[prefix+'input_tokens']=int(counts[0]+counts[1])
    row['standard_api_cny']=fixed_cost(*totals);row['standard_full_api_cny']=fixed_cost(*full)
    row['standard_api_saving']=1-row['standard_api_cny']/row['standard_full_api_cny']
    for idx,phase in enumerate(phases):
        counts=by_phase[idx]
        row['standard_'+phase+'_cny']=fixed_cost(*counts)
        row.update({phase+'_'+k:int(v) for k,v in zip(BUCKETS,counts)})

def metered(path):
    if not path.exists():return False
    with path.open() as f:return 'standard_api_cny' in f.readline()

def save_metered(path,rows,existing_valid):
    if existing_valid:
        with path.open() as f:previous=list(csv.DictReader(f))
        assert len(previous)==len(rows)
        for old,new in zip(previous,rows):
            for k in ['setting','oracle','method','seed','budget','labels','final_tp','final_fp','final_fn','final_tn']:
                assert old[k]==str(new[k]),(path,k,old[k],new[k])
            for k in ['api_cny','full_api_cny','training_cny','routing_cny','audit_cny','fallback_cny','target_cny','review_cny']:
                assert abs(float(old[k])-new[k])<1e-9,(path,k)
            old.update({k:v for k,v in new.items() if k not in old})
        rows=previous
    csvout(path,rows)
