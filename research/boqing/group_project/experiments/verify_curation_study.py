"""Check label accounting, split isolation, cached-baseline reproduction and outputs."""
import sys
sys.path.insert(0, '/private/tmp/de-pilot-ml')
from collections import Counter
import hashlib
import json

import numpy as np
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

import deepseek_smoke as s
from diagnose_lr import load
from proxy_pilot import metrics
from pilot_scan import ROOT, OUT
from curation_prepare import DEST, EVAL, canonical, title_of


def main():
    rows, references, X, oracle, gold, costs = load()
    test_rows = s.jsonl(EVAL/'inputs.jsonl')
    test_labels = {r['row_id']:r for r in s.jsonl(EVAL/'reference-labels.jsonl')}
    test_y = np.array([test_labels[r['row_id']]['reference_label'] for r in test_rows])
    test_X = np.load(EVAL/'embeddings.npy')
    records = json.loads((DEST/'results.json').read_text())['records']
    arrays = np.load(DEST/'row-level-results.npz')
    old_random = {(r['seed'],r['budget']):r for r in json.loads((OUT/'lr-diagnosis-2026-12-08/grid-results.json').read_text())['records'] if r['C']==10}
    old_nn = {(r['seed'],r['budget']):r for r in json.loads((OUT/'lr-diagnosis-2026-12-08/nn-results.json').read_text())['records'] if r['C']==10}
    verified = reproduced = refitted = 0
    error_summary = []
    with threadpool_limits(limits=1):
        for r in records:
            key=f"{r['method']}_{r['seed']}_{r['budget']}"
            selected=arrays[key+'_train']
            known=np.unpackbits(arrays[key+'_known'])[:len(X)].astype(bool)
            output=np.unpackbits(arrays[key+'_final'])[:len(X)].astype(int)
            assert len(selected)==len(set(selected))==r['budget'] and known[selected].all()
            a=r['audit']
            assert int(known.sum())==a['unique_oracle_labels']
            assert a['training_labels']+a['audit_labels']+a['fallback_remaining_labels']==a['unique_oracle_labels']
            assert int((~known).sum())==a['proxy_decisions_retained']
            assert abs(costs[known].sum()-a['logical_api_cost_cny'])<1e-10
            assert np.array_equal(output[known],oracle[known])
            assert metrics(output,gold)==a['final_reference_metrics']
            if a['fallback']:
                assert known.all() and np.array_equal(output,oracle)
            if not r['one_class']:
                score=arrays[key+'_test_scores']
                assert metrics((score>=.5).astype(int),test_y)==r['test_metrics']
            if r['method'] in ('random','nearest_neighbor') and r['budget'] in (200,500,1000):
                old=(old_random if r['method']=='random' else old_nn)[r['seed'],r['budget']]
                assert old['one_class']==r['one_class']
                if not r['one_class']:
                    assert old['pre_reference_metrics']==r['pre_query_reference_metrics']
                    assert old['audit']['unique_oracle_labels']==a['unique_oracle_labels']
                    assert old['audit']['audit_pass']==a['audit_pass']
                    assert abs(old['audit']['logical_api_cost_cny']-a['logical_api_cost_cny'])<1e-10
                reproduced+=1
            if r['seed']==11 and r['budget']==1000:
                model=LogisticRegression(C=10,class_weight='balanced',solver='lbfgs',max_iter=1000)
                model.fit(X[selected],oracle[selected])
                scores=model.predict_proba(X)[:,1]
                assert np.array_equal(output[~known],(scores[~known]>=.5).astype(int))
                eval_scores=model.predict_proba(test_X)[:,1]
                assert np.allclose(eval_scores,arrays[key+'_test_scores'],atol=1e-7)
                predictions=(eval_scores>=.5).astype(int)
                fp=np.flatnonzero((predictions==1)&(test_y==0))
                fn=np.flatnonzero((predictions==0)&(test_y==1))
                error_summary.append({'method':r['method'],'seed':11,'budget':1000,
                    'false_positive_classes':dict(Counter(test_labels[test_rows[i]['row_id']]['source_class'] for i in fp)),
                    'false_negatives':len(fn),'test_metrics':metrics(predictions,test_y)})
                refitted+=1
            verified+=1
    assert {r['row_id'] for r in rows}.isdisjoint(r['row_id'] for r in test_rows)
    assert {canonical(r['text']) for r in rows}.isdisjoint(canonical(r['text']) for r in test_rows)
    assert {title_of(r['text']) for r in rows}.isdisjoint(title_of(r['text']) for r in test_rows)
    # The pre-existing portable manifest provides independent hashes from before this study.
    manifest=json.loads((ROOT.parent/'windows-qwen-handoff/MANIFEST.json').read_text())
    old_files=0
    for name,meta in manifest['files'].items():
        if name.startswith('experiments/artifacts/') and 'curation-study-' not in name:
            path=ROOT.parent/name
            assert path.exists() and hashlib.sha256(path.read_bytes()).hexdigest()==meta['sha256'],name
            old_files+=1
    summary={'policies_verified':verified,'original_random_nn_policies_reproduced':reproduced,
             'independent_model_refits':refitted,'original_artifact_files_unchanged':old_files,
             'unique_label_cost_and_output_provenance':'passed','test_scores_and_metrics':'passed',
             'train_test_rows_texts_titles_disjoint':True,'new_paid_api_calls':0}
    s.save(DEST/'independent-verification.json',summary)
    s.save(DEST/'test-error-summary.json',error_summary)
    print(json.dumps(summary,indent=2))
    print(json.dumps(error_summary,indent=2))


if __name__=='__main__':
    main()
