"""Freeze public inputs and embed the full source splits using the round-one encoder."""
import argparse
import csv
import hashlib
import io
import json
import os
import shutil
import time
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np

EXP = Path(__file__).resolve().parents[1]
OUT = EXP / 'artifacts/workplan-no-jev-v1'
REV = '1110a243fdf4706b3f48f1d95db1a4f5529b4d41'
MODEL = 'sentence-transformers/all-MiniLM-L6-v2'


def save(path, obj):
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + '\n')
    os.replace(tmp, path)


def digest(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def banking():
    folder = EXP / 'data/banking77'
    folder.mkdir(exist_ok=True)
    if (folder / 'source.json').exists():
        meta = json.loads((folder / 'source.json').read_text())
        assert all(digest(folder / n) == v['sha256'] for n, v in meta['files'].items())
        return
    def get(url):
        with urlopen(Request(url, headers={'User-Agent': 'Project6-course-research'}), timeout=40) as r:
            return r.read()
    repo = 'PolyAI-LDN/task-specific-datasets'
    rev = '57ec275d8078af65b7731c2a98be812d844a6d6b'
    meta = {}
    for name in ('train.csv', 'test.csv', 'categories.json'):
        url = f'https://raw.githubusercontent.com/{repo}/{rev}/banking_data/{name}'
        raw = get(url)
        if name.endswith('.csv'):
            assert len(list(csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))))) == (10003 if name=='train.csv' else 3080)
        else:
            assert len(json.loads(raw)) == 77
        p = folder / name
        if p.exists():
            assert p.read_bytes() == raw
        else:
            p.write_bytes(raw)
        meta[name] = {'url': url, 'sha256': digest(p), 'bytes': len(raw)}
    save(folder / 'source.json', {'revision': rev, 'files': meta})
    print('Pinned Banking77 source', rev, flush=True)


def jigsaw():
    folder=EXP/'data/jigsaw';folder.mkdir(exist_ok=True)
    rev='50f3c926ec8c07b440cb17b55d8cd80e8484497e'
    sha='bd4084611bd27c939ba98e5e63bc3e5a2c1a4e99477dcba46c829e4c986c429d'
    repo='thesofakillers/jigsaw-toxic-comment-classification-challenge'
    url='https://huggingface.co/datasets/'+repo+'/resolve/'+rev+'/train.csv'
    path=folder/'train.csv'
    if not path.exists():
        part=folder/'train.csv.part'
        with urlopen(url,timeout=120) as response,part.open('wb') as target:
            shutil.copyfileobj(response,target)
        assert digest(part)==sha;part.replace(path)
    assert digest(path)==sha
    with path.open(encoding='utf-8-sig') as f:
        pairs=[(r['id'],int(r['threat'])) for r in csv.DictReader(f)]
    assert len(pairs)==len({i for i,v in pairs})==159571 and sum(v for i,v in pairs)==478
    save(folder/'source.json',dict(upstream='Jigsaw Toxic Comment Classification Challenge on Kaggle',mirror=repo,url=url,revision=rev,sha256=sha,rows=len(pairs),threat=478))


def texts(split):
    if split.startswith('dbpedia-'):
        import pyarrow.parquet as pq
        p = EXP / 'data' / (split + '.parquet')
        table = pq.read_table(p, columns=['title', 'content']).to_pydict()
        return p, [f'Title: {t}\nDescription: {c}' for t, c in zip(table['title'], table['content'])]
    if split.startswith('banking-'):
        p = EXP / 'data/banking77' / (split.split('-')[1]+'.csv')
        with p.open(encoding='utf-8-sig') as f:
            return p, [r['text'] for r in csv.DictReader(f)]
    if split == 'jigsaw-train':
        p = EXP / 'data/jigsaw/train.csv'
        with p.open(encoding='utf-8-sig') as f:
            return p, [r['comment_text'].strip() for r in csv.DictReader(f)]
    raise ValueError(split)


def embed(splits, require_mps):
    import fcntl
    import torch
    from transformers import AutoModel, AutoTokenizer
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    if require_mps and device != 'mps':
        raise RuntimeError('GPU is not exposed in this environment')
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REV, local_files_only=True)
    model = AutoModel.from_pretrained(MODEL, revision=REV, local_files_only=True, use_safetensors=True).to(device).eval()
    torch.set_num_threads(4)
    dest = OUT / 'vectors'
    dest.mkdir(parents=True, exist_ok=True)
    for split in splits:
        src, rows = texts(split)
        p, log = dest / (split+'.npy'), dest / (split+'.json')
        with (dest / (split+'.lock')).open('a') as fd:
            fcntl.flock(fd, fcntl.LOCK_EX)
            frozen = {'source_sha256': digest(src), 'rows': len(rows), 'model': MODEL, 'revision': REV,
                      'max_length': 256, 'pooling': 'masked mean, L2 normalized', 'device': device}
            if log.exists():
                meta = json.loads(log.read_text())
                assert all(meta[k] == v for k,v in frozen.items())
                if meta.get('complete'):
                    assert digest(p) == meta['vectors_sha256']
                    continue
                mem = np.load(p, mmap_mode='r+')
            else:
                mem = np.lib.format.open_memmap(p, mode='w+', dtype=np.float32, shape=(len(rows),384))
                meta = dict(frozen, completed_rows=0, inference_seconds=0.)
                save(log,meta)
            for start in range(meta['completed_rows'], len(rows), 2048):
                stop = min(start+2048,len(rows))
                t = time.perf_counter()
                with torch.inference_mode():
                    for i in range(start,stop,128):
                        j = min(i+128,stop)
                        b = tok(rows[i:j],padding=True,truncation=True,max_length=256,return_tensors='pt').to(device)
                        h = model(**b).last_hidden_state
                        mask = b['attention_mask'].unsqueeze(-1)
                        mem[i:j] = torch.nn.functional.normalize((h*mask).sum(1)/mask.sum(1).clamp(min=1),dim=1).cpu().numpy()
                assert np.allclose(np.linalg.norm(mem[start:stop],axis=1),1.,atol=1e-5)
                meta['inference_seconds'] += time.perf_counter()-t
                mem.flush(); meta['completed_rows'] = stop
                save(log,meta)
                if start%40960==0: print(split,stop,'/',len(rows),device,flush=True)
            meta.update(complete=True,vectors_sha256=digest(p))
            save(log,meta)
            print('Complete',split,len(rows),device,round(meta['inference_seconds'],1),'s',flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('action',choices=['banking','jigsaw','embed'])
    ap.add_argument('splits',nargs='*')
    ap.add_argument('--require-mps',action='store_true')
    args=ap.parse_args()
    if args.action=='banking': banking()
    elif args.action=='jigsaw': jigsaw()
    else: embed(args.splits,args.require_mps)
