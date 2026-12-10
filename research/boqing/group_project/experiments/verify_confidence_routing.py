"""Reconstruct gate/audit provenance; quantify audit randomness without selecting lucky seeds."""
import hashlib
import json

import numpy as np

import deepseek_smoke as s
from diagnose_lr import load
from proxy_pilot import metrics
from curation_study import audit_output
from confidence_routing import DEST, key_for, save_csv
from pilot_scan import ROOT


def main():
    rows, _, X, oracle, reference, costs=load()
    records=json.loads((DEST/'results.json').read_text())['records']
    arrays=np.load(DEST/'model-scores-and-training.npz')
    masks=np.load(DEST/'policy-masks.npz')
    verified=0; controls=0; primary_outputs=[]
    for r in records:
        prefix=f"{r['method']}_{r['seed']}_{r['budget']}"
        key=key_for(r['method'],r['seed'],r['budget'],r['threshold'])
        train=arrays[prefix+'_train']; trained=np.zeros(len(X),bool);trained[train]=True
        unpack=lambda name:np.unpackbits(masks[key+'_'+name])[:len(X)].astype(bool)
        routed=unpack('routing'); audited=unpack('audit'); fallback=unpack('fallback')
        known=unpack('known'); output=unpack('output').astype(int)
        assert np.all(trained.astype(int)+routed+audited+fallback<=1)
        assert np.array_equal(known,trained|routed|audited|fallback)
        assert np.array_equal(output[known],oracle[known])
        assert not output[~known].any()
        assert metrics(output,reference)==r['final_reference_metrics']
        assert metrics(output,oracle)==r['final_oracle_metrics']
        assert abs(costs[known].sum()-r['logical_api_cost_cny'])<1e-12
        assert known.sum()==r['unique_oracle_labels']
        for name,mask in [('training',trained),('routing',routed),('audit',audited),('fallback',fallback)]:
            assert int(mask.sum())==r[name+'_labels']
            assert abs(costs[mask].sum()-r[name+'_cost_cny'])<1e-12
        if not r['one_class']:
            score=arrays[prefix+'_score']
            assert np.array_equal(routed,(~trained)&(score>=r['threshold']))
            skipped=(~trained)&(~routed)
            assert int(skipped.sum())==r['auto_no_before_audit']
            initial=trained|routed
            prediction=np.zeros(len(X),dtype=int);prediction[initial]=oracle[initial]
            assert metrics(prediction,reference)==r['pre_reference_metrics']
            if r['threshold']==0:
                assert known.all() and not audited.any() and not fallback.any()
                assert np.array_equal(output,oracle)
                controls+=1
            if r['threshold']==1:
                assert not routed.any()
                controls+=1
        if r['primary_policy']:
            sources=np.full(len(X),'auto_no',dtype=object)
            sources[trained]='training';sources[routed]='routing';sources[audited]='audit';sources[fallback]='fallback'
            selected=[]
            for i,row in enumerate(rows):
                selected.append({'row_id':row['row_id'],'lr_score':float(score[i]),
                    'output_source':sources[i],'charged_oracle':bool(known[i]),
                    'final_label':int(output[i]),'oracle_label_evaluator_only':int(oracle[i]),
                    'reference_label':int(reference[i]),'charged_cost_cny':float(costs[i]) if known[i] else 0.})
            save_csv(DEST/f"primary-seed-{r['seed']}-rows.csv",selected)
            primary_outputs.append({'seed':r['seed'],'auto_no_retained':int((~known).sum()),
                                    'differences_from_full_oracle':int((output!=oracle).sum())})
        verified+=1
    manifest=json.loads((ROOT.parent/'windows-qwen-handoff/MANIFEST.json').read_text())
    unchanged=0
    for relative,meta in manifest['files'].items():
        if relative.startswith('experiments/artifacts/') and 'confidence-routing-' not in relative:
            assert hashlib.sha256((ROOT.parent/relative).read_bytes()).hexdigest()==meta['sha256'],relative
            unchanged+=1
    s.save(DEST/'verification.json',{'policies_verified':verified,'all_routed_masks_reconstructed':True,
           'stage_counts_costs_output_provenance':'passed','boundary_control_checks':controls,
           'original_artifact_files_unchanged':unchanged,'primary_output_provenance':primary_outputs,
           'new_api_calls':0})

    # This follow-up addresses non-monotone costs caused by the coarse audit schedule.
    # It varies the audit randomness only, never the model/selection or threshold after auditing.
    sensitivity_plan={'created_at_utc':s.now(),'reason':'Check whether threshold cost differences rely on the original five audit permutations.',
        'model_seeds':[11,23,37,53,71],'audit_replicates_per_model':20,
        'policies':['original_proxy',.01,.05,.1,.2],
        'audit_seed':'900000 + model_seed*100 + replicate; replicate=0..19',
        'scope':'Audit-cost sensitivity on fixed development models; not independent data, not a95% coverage validation and no best-seed selection.'}
    if not (DEST/'audit-randomness-plan.json').exists():
        s.save(DEST/'audit-randomness-plan.json',sensitivity_plan)
    sensitivity=[]
    for seed in [11,23,37,53,71]:
        prefix=f'nearest_neighbor_{seed}_1000'
        train=arrays[prefix+'_train']; score=arrays[prefix+'_score']
        trained=np.zeros(len(X),bool);trained[train]=True
        for policy in ['original_proxy',.01,.05,.1,.2]:
            if policy=='original_proxy':
                known=trained.copy();pred=(score>=.5).astype(int);pred[train]=oracle[train]
            else:
                known=trained|((~trained)&(score>=policy))
                pred=np.zeros(len(X),dtype=int);pred[known]=oracle[known]
            for replicate in range(20):
                audit_seed=900000+seed*100+replicate
                a,output,paid=audit_output(pred,np.flatnonzero(known),oracle,reference,costs,audit_seed,1000)
                sensitivity.append({'model_seed':seed,'audit_replicate':replicate,'policy':str(policy),
                    'audit_seed':audit_seed,'unique_oracle_labels':a['unique_oracle_labels'],
                    'api_cost_cny':a['logical_api_cost_cny'],'api_savings_fraction':a['api_savings_fraction'],
                    'audit_pass':a['audit_pass'],'stop_fraction':a['looks'][-1]['fraction'],
                    'reference_precision':metrics(output,reference)['precision'],
                    'reference_recall':metrics(output,reference)['recall']})
        print('Audit randomness checked for NN model',seed,flush=True)
    save_csv(DEST/'audit-randomness-runs.csv',sensitivity)
    summary=[]
    for policy in ['original_proxy','0.01','0.05','0.1','0.2']:
        a=[r for r in sensitivity if r['policy']==policy]
        values=np.array([r['api_cost_cny'] for r in a])
        summary.append({'policy':policy,'audit_runs':len(a),'fixed_models':5,
            'mean_api_cost_cny':float(values.mean()),'min_api_cost_cny':float(values.min()),
            'max_api_cost_cny':float(values.max()),'mean_api_savings_fraction':float(1-values.mean()/costs.sum()),
            'stops_at20':sum(r['stop_fraction']==.2 for r in a),
            'stops_at50':sum(r['stop_fraction']==.5 for r in a),
            'stops_at80':sum(r['stop_fraction']==.8 for r in a),
            'stops_at100':sum(r['stop_fraction']==1 for r in a)})
    s.save(DEST/'audit-randomness-summary.json',summary)
    print(json.dumps({'verification':'passed','unchanged':unchanged,'audit_sensitivity':summary},indent=2))


if __name__=='__main__':
    main()
