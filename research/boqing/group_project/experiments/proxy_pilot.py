"""Frozen MiniLM + random LR and the planned finite-population audit replay."""
import sys
sys.path.insert(0, '/private/tmp/de-pilot-ml')
import argparse
import json
import math
from pathlib import Path
import time
import numpy as np
import deepseek_smoke as s
from pilot_scan import OUT


def embed():
    import requests
    import torch
    from transformers import AutoModel, AutoTokenizer
    name='sentence-transformers/all-MiniLM-L6-v2'
    meta=requests.get('https://huggingface.co/api/models/'+name,timeout=20)
    meta.raise_for_status()
    revision=meta.json()['sha']
    started=time.perf_counter()
    tokenizer=AutoTokenizer.from_pretrained(name,revision=revision)
    model=AutoModel.from_pretrained(name,revision=revision,use_safetensors=True).eval()
    device='mps' if torch.backends.mps.is_available() else 'cpu'
    torch.set_num_threads(6)
    model.to(device)
    rows=s.jsonl(OUT/'inputs.jsonl')
    encoded=[]
    compute_start=time.perf_counter()
    for start in range(0,len(rows),128):
        batch=tokenizer([r['text'] for r in rows[start:start+128]],padding=True,
                        truncation=True,max_length=256,return_tensors='pt').to(device)
        with torch.inference_mode():
            output=model(**batch).last_hidden_state
            mask=batch['attention_mask'].unsqueeze(-1)
            vectors=(output*mask).sum(1)/mask.sum(1).clamp(min=1)
            vectors=torch.nn.functional.normalize(vectors,p=2,dim=1)
        encoded.append(vectors.cpu().numpy())
        if start%1280==0:print('Embedded',min(start+128,len(rows)),'/',len(rows),flush=True)
    matrix=np.concatenate(encoded)
    assert matrix.shape==(10000,384) and np.isfinite(matrix).all()
    np.save(OUT/'embeddings.npy',matrix)
    s.save(OUT/'embedding-config.json',{'model':name,'revision':revision,'device':device,
        'max_length':256,'pooling':'attention-mask mean','normalization':'L2','batch_size':128,
        'torch_threads':6,'inputs_sha256':s.digest(rows),'compute_seconds':time.perf_counter()-compute_start,
        'load_and_compute_seconds':time.perf_counter()-started,'local_compute_cost_cny':None})
    print('Embeddings complete',flush=True)


def interval(N,n,x,alpha=.005):
    from scipy.stats import hypergeom
    if n==N:return x,x
    if n==0:return 0,N
    lo,hi=x,N-n+x
    while lo<hi:
        mid=(lo+hi)//2
        if hypergeom.sf(x-1,N,mid,n)>=alpha/2:hi=mid
        else:lo=mid+1
    lower=lo
    lo,hi=x,N-n+x
    while lo<hi:
        mid=(lo+hi+1)//2
        if hypergeom.cdf(x,N,mid,n)>=alpha/2:lo=mid
        else:hi=mid-1
    return lower,lo


def metrics(pred,gold):
    tp=int(((pred==1)&(gold==1)).sum()); fp=int(((pred==1)&(gold==0)).sum())
    fn=int(((pred==0)&(gold==1)).sum()); tn=int(((pred==0)&(gold==0)).sum())
    ratio=lambda a,b:a/b if b else None
    return {'tp':tp,'fp':fp,'tn':tn,'fn':fn,'precision':ratio(tp,tp+fp),
            'recall':ratio(tp,tp+fn),'f1':ratio(2*tp,2*tp+fp+fn),'fpr':ratio(fp,fp+tn)}


def evaluate():
    from sklearn.linear_model import LogisticRegression
    from threadpoolctl import threadpool_limits
    # Check finite-population interval inversion against enumeration on a small population.
    from scipy.stats import hypergeom
    for N in range(1,15):
        for n in range(N+1):
            for x in range(n+1):
                a,b=interval(N,n,x)
                feasible=[k for k in range(x,N-n+x+1)
                          if hypergeom.sf(x-1,N,k,n)>=.0025 and hypergeom.cdf(x,N,k,n)>=.0025]
                assert (a,b)==(min(feasible),max(feasible))
    rows=s.jsonl(OUT/'inputs.jsonl'); ids=[r['row_id'] for r in rows]
    reference={r['row_id']:r['reference_label'] for r in s.jsonl(OUT/'reference-labels.jsonl')}
    records={r['row_id']:r for p in (OUT/'cache').glob('*.json') for r in [json.loads(p.read_text())]}
    assert len(records)==10000
    gold=np.array([reference[i] for i in ids]); oracle=np.array([records[i]['prediction'] for i in ids])
    costs=np.array([records[i]['cost_cny'] for i in ids]); X=np.load(OUT/'embeddings.npy')
    embedding=json.loads((OUT/'embedding-config.json').read_text())
    assert embedding['inputs_sha256']==s.digest(rows)
    results=[]
    for seed in [11,23,37,53,71]:
        trajectory=np.random.default_rng(seed).permutation(10000)
        for budget in [200,500,1000]:
            started=time.perf_counter(); train=trajectory[:budget]
            known=np.zeros(10000,dtype=bool); known[train]=True
            pre=None; audit=[]; passed=False; bounds=None; training_positive=int(oracle[train].sum())
            train_start=time.perf_counter()
            if np.unique(oracle[train]).size==2:
                with threadpool_limits(limits=1):
                    model=LogisticRegression(C=1,class_weight='balanced',solver='lbfgs',max_iter=1000)
                    model.fit(X[train],oracle[train])
                    pred=(model.predict_proba(X)[:,1]>=.5).astype(int)
                pred[train]=oracle[train]
                pre=metrics(pred,gold)
                plus=np.flatnonzero((~known)&(pred==1)); minus=np.flatnonzero((~known)&(pred==0))
                plus=np.random.default_rng(np.random.SeedSequence([seed,budget,0])).permutation(plus)
                minus=np.random.default_rng(np.random.SeedSequence([seed,budget,1])).permutation(minus)
                training_seconds=time.perf_counter()-train_start
                for fraction in [.05,.2,.5,.8,1.]:
                    p=plus[:math.ceil(len(plus)*fraction)]; m=minus[:math.ceil(len(minus)*fraction)]
                    known[p]=True;known[m]=True
                    lp,_=interval(len(plus),len(p),int(oracle[p].sum()))
                    _,um=interval(len(minus),len(m),int(oracle[m].sum()))
                    K=training_positive
                    plb=(K+lp)/(K+len(plus)) if K+len(plus) else 0
                    rlb=(K+lp)/(K+lp+um) if K+lp+um else 0
                    audit.append({'fraction':fraction,'sample_plus':len(p),'sample_minus':len(m),
                                  'precision_lower':plb,'recall_lower':rlb})
                    if plb>=.9 and rlb>=.9:
                        passed=True;bounds=audit[-1];break
                if passed:pred[known]=oracle[known]
                else:known[:]=True;pred=oracle.copy()
            else:
                training_seconds=time.perf_counter()-train_start
                known[:]=True;pred=oracle.copy()
            final=metrics(pred,gold)
            result={'seed':seed,'training_budget':budget,'training_positives':training_positive,
                'one_class_fallback':pre is None,'pre_audit_reference_metrics':pre,
                'audit_pass':passed,'audit_checkpoints':audit,'certified_bounds':bounds,
                'fallback':not passed,'unique_oracle_labels':int(known.sum()),
                'logical_api_cost_cny':float(costs[known].sum()),'full_scan_api_cost_cny':float(costs.sum()),
                'api_savings_fraction':float(1-costs[known].sum()/costs.sum()),
                'local_train_infer_seconds':training_seconds,'local_policy_seconds':time.perf_counter()-started,
                'cold_embedding_compute_seconds':embedding['compute_seconds'],
                'local_compute_cost_cny':None,'final_reference_metrics':final,
                'reference_quality_feasible':bool(final['precision'] is not None and final['precision']>=.9 and final['recall']>=.9),
                'actual_new_api_calls':0,'trained_row_ids':[ids[i] for i in train],
                'charged_row_ids':[ids[i] for i in np.flatnonzero(known)]}
            results.append(result)
            print('seed',seed,'budget',budget,'labels',known.sum(),'audit',passed,flush=True)
    s.save(OUT/'random-lr-results.json',{'policies':results,'protocol':'planned 5-look, 2-stratum hypergeometric audit; delta=.05, each two-sided interval failure=.005',
        'interval_validation':'small-population inversion vs enumeration passed','label_source':'cached DeepSeek labels revealed by selected row IDs',
        'currency':'CNY','cost_scope':'API-only savings; local compute timed but unpriced; not an end-to-end payoff conclusion',
        'new_api_calls':0,'sampler':'uniform random permutation; initial100 included in every cumulative budget',
        'proxy':'frozen normalized MiniLM + class-weighted logistic regression, C=1, threshold=.5',
        'audit_seeds':'SeedSequence([sampler_seed,training_budget,stratum])'} )


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['embed','evaluate']);a=p.parse_args()
    embed() if a.command=='embed' else evaluate()
