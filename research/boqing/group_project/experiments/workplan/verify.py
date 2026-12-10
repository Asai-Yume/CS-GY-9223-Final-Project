"""Check table coverage, paired comparisons, cost identities, sources and reference blindness."""
import json
import platform
import sqlite3
import unittest
from importlib.metadata import version
from pathlib import Path
import numpy as np
import pandas as pd
from prepare import OUT,EXP,save,digest
from datasets import INTENTS,PAID,VEC
from stress import SETTINGS
from test_policies import ReplayChecks
from token_costs import BUCKETS,fixed_cost

def main():
    check=unittest.TextTestRunner(verbosity=1).run(unittest.defaultTestLoader.loadTestsFromTestCase(ReplayChecks))
    assert check.wasSuccessful()
    paid=json.loads((OUT/'paid-summary.json').read_text());assert paid['valid']==paid['expected']==574866 and paid['complete']
    vectors={}
    for name,n in [('dbpedia-train',560000),('dbpedia-test',70000),('jigsaw-train',159571),('banking-train',10003),('banking-test',3080)]:
        m=json.loads((VEC/(name+'.json')).read_text());assert m['complete'] and m['rows']==m['completed_rows']==n and digest(VEC/(name+'.npy'))==m['vectors_sha256']
        vectors[name]={'rows':n,'sha256':m['vectors_sha256'],'seconds':m['inference_seconds']}
    files=sorted((OUT/'replays-v2').glob('*.csv'));assert len(files)==950,len(files)
    df=pd.concat([pd.read_csv(f) for f in files],ignore_index=True)
    assert len(df)==19000 and (df.active_timing==1).all() and (df.calibration_streamed==1).all()
    for keys,group in df.groupby(['setting','oracle','method','budget']):
        expected=25 if keys[0].startswith('controlled/') else 5
        assert len(group)==expected and group.seed.nunique()==5,keys
        if expected==25:assert group[['table_seed','seed']].drop_duplicates().shape[0]==25
    phases=['training','routing','audit','fallback','target','review']
    assert (df[[p+'_labels' for p in phases]].sum(axis=1)==df.labels).all()
    assert np.allclose(df[[p+'_cny' for p in phases]].sum(axis=1),df.api_cny,atol=1e-9)
    for bucket in BUCKETS:
        assert df[bucket].notna().all() and (df[bucket]>=0).all()
        assert (df[[p+'_'+bucket for p in phases]].sum(axis=1)==df[bucket]).all()
        assert (df[bucket]<=df['full_'+bucket]).all()
    assert (df.input_tokens==df.input_cache_hit_tokens+df.input_cache_miss_tokens).all()
    for phase in phases:
        assert np.allclose(df['standard_'+phase+'_cny'],fixed_cost(*(df[phase+'_'+b] for b in BUCKETS)),rtol=0,atol=1e-10)
    assert np.allclose(df.standard_api_cny,fixed_cost(*(df[b] for b in BUCKETS)),rtol=0,atol=1e-10)
    assert np.allclose(df.standard_full_api_cny,fixed_cost(*(df['full_'+b] for b in BUCKETS)),rtol=0,atol=1e-10)
    assert (df.standard_api_cny<=df.api_cny+1e-9).all() and (df.api_cny<=2*df.standard_api_cny+1e-9).all()
    assert ((df.labels>=0)&(df.labels<=df.n)&(df.api_cny<=df.full_api_cny+1e-8)).all()
    assert (df.final_tp+df.final_fp+df.final_fn+df.final_tn==df.n).all()
    per_class=pd.read_csv(OUT/'dbpedia-fullscan-by-class.csv')
    natural=pd.read_csv(OUT/'fullscan-human-quality.csv').set_index('task')
    for task in ['film','organism']:
        part=per_class[per_class.task==task]
        assert part.source_class.nunique()==len(part)==14 and part.rows.sum()==150000
        assert (part[['tp','fp','fn','tn']].sum()==natural.loc[task,['tp','fp','fn','tn']]).all()
    overlap=json.loads((OUT/'film-prompt-overlap.json').read_text())
    assert 0<overlap['positive']<overlap['n'] and overlap['historical_prompt']!=overlap['j5_prompt']
    for method in ('historical','j5'):
        result=overlap[method]
        assert sum(result[p] for p in ['tp','fp','fn','tn'])==overlap['n'] and result['tp']+result['fn']==overlap['positive']
    net_yes=lambda a:a['tp']+a['fp']
    assert net_yes(overlap['j5'])-net_yes(overlap['historical'])==overlap['historical_no_j5_yes']-overlap['historical_yes_j5_no']
    census=df[df.labels==df.n];assert (census.oracle_final_fp+census.oracle_final_fn==0).all()
    house=df[df.method=='S1'];assert (house.labels==house.n).all() and np.allclose(house.api_cny,house.full_api_cny)
    paired=house.assign(table_seed=house.table_seed.fillna(-1)).pivot(index=['setting','table_seed','seed'],columns='oracle',values='full_api_cny')
    assert np.allclose(paired.human,paired.deepseek,atol=1e-10)
    assert (df[df.method=='TAR-target'].oracle_final_fp==0).all()
    n_control={}
    for name,nfiles,rows in [('controlled-grid',280,40320),('controlled-scale',50,7200),('scale-routing',50,1000),('official-test-grid',280,13440)]:
        ff=sorted((OUT/name).glob('*.csv'));assert len(ff)==nfiles
        d=pd.concat([pd.read_csv(f) for f in ff],ignore_index=True);assert len(d)==rows
        if name=='official-test-grid':assert (d.heldout_rows==56000).all() and (d.design_rows==14000).all()
        elif name=='scale-routing':assert (d.calibration_streamed==1).all()
        else:
            assert (d.active_timing==1).all() and (d.labels<=d.n).all()
            assert (d.false_reject==((~d.accepted)&(d.decision_recall>=.9))).all()
            if name=='controlled-grid':assert (d.design_rows==14000).all()
        n_control[name]=len(d)
    with sqlite3.connect(OUT/'deepseek-workplan.sqlite') as db:
        n,nuniq=db.execute("select count(*),count(distinct json_extract(data,'$.id')) from attempts where json_type(data,'$.usage')='object'").fetchone();assert n==nuniq
        db.execute('attach database ? as prior',(str(OUT/'round1-receipts.sqlite'),))
        assert db.execute("select count(*) from attempts a join prior.receipt r on r.id=json_extract(a.data,'$.id')").fetchone()[0]==0
    new=pd.read_csv(OUT/'new-cost-ledger.csv')
    assert new.complete.all() and new.valid.sum()==574866 and new.known_cny.sum()+new.unknown_cny_reserve.sum()<90
    assert np.allclose(new.standard_offpeak_cny,fixed_cost(new.hits,new.misses,new.output),rtol=0,atol=1e-10)
    for row in new.itertuples():
        baseline=house[(house.setting=='new/'+row.task)&(house.oracle=='deepseek')]
        assert np.allclose(baseline.standard_api_cny,row.standard_offpeak_cny,rtol=0,atol=1e-9)
        assert all((baseline[b]==amount).all() for b,amount in zip(BUCKETS,(row.hits,row.misses,row.output)))
    old=json.loads((OUT/'ledger-summary.json').read_text());assert old['receipts']==221988
    assert abs(paid['known_cny']-new.known_cny.sum())<1e-7
    combined=pd.read_csv(OUT/'combined-cost-ledger.csv')
    current=combined[combined.job.str.startswith('J5/')]
    sensitivity=pd.read_csv(OUT/'primary-response-sensitivity.csv').set_index('task')
    assert len(current)==2*len(PAID)+(sensitivity.primary_unanswered>0).sum() and current.job.is_unique
    assert (sensitivity.primary_answered+sensitivity.primary_unanswered==sensitivity.rows).all()
    assert sensitivity.primary_unanswered.sum()==paid['secondary_labels']
    scored=natural.join(sensitivity,validate='one_to_one')
    for metric in ('precision','recall'):
        assert (scored[metric]>=scored['min_'+metric]-1e-12).all() and (scored[metric]<=scored['max_'+metric]+1e-12).all()
    assert current.receipts.sum()==nuniq and current.attempts_without_usage.sum()==new.unknown_usage.sum()
    assert np.isclose(current.known_cny.sum(),paid['known_cny'],rtol=0,atol=1e-7)
    assert np.isclose(combined.known_cny.sum(),old['known_cny']+paid['known_cny'],rtol=0,atol=1e-7)
    assert np.isclose(combined.standard_offpeak_cny.sum(),old['known_cny']+paid['standard_offpeak_cny'],rtol=0,atol=1e-7)
    assert combined.attempts_without_usage.sum()==old['unknown_records']+new.unknown_usage.sum()
    with sqlite3.connect(OUT/'round1-receipts.sqlite') as db:
        n,fee=db.execute('select count(distinct id),sum(cny) from receipt').fetchone()
        assert n==old['receipts'] and abs(old['known_cny']-fee)<1e-7
    for oracle,n in [('human',77),('deepseek',5)]:
        b=pd.read_csv(OUT/('banking-holdout-'+oracle+'.csv'));assert len(b)==n*2*5 and (b.n_test==3080).all() and (b.positive_test==40).all()
        assert (b.text_disjoint_test_rows==3074).all() and b.text_disjoint_proxy_f1.between(0,1).all()
    vote=pd.read_csv(OUT/'toxic-vote-bands.csv')
    assert set(vote.prompt)=={'A','B','J5'} and (vote.groupby('prompt').n.sum()==48998).all()
    cover=pd.read_csv(OUT/'certificate-coverage.csv');assert cover.trials.sum()==280000 and (cover.one_sided_95_upper<.05).all()
    ab=pd.read_csv(OUT/'lean-audit-ablation.csv');assert len(ab)==300
    assert (ab.groupby(['setting','seed']).initial_labels.nunique()==1).all()
    historical=ab[(ab.rule=='historical')&(ab.schedule=='fractional')]
    original=df[(df.oracle=='deepseek')&(df.method=='S6-original')&(~df.setting.str.startswith('controlled/'))]
    joined=historical.merge(original,on=['setting','seed'],validate='one_to_one')
    assert len(joined)==75 and np.allclose(joined.cny,joined.api_cny) and (joined.paid_rows==joined.labels).all()
    assert np.allclose(joined.standard_api_cny_x,joined.standard_api_cny_y,rtol=0,atol=1e-9)
    front=pd.read_csv(OUT/'break-even-frontier.csv');assert len(front)==31*2*4*4*2*2
    keys=['setting','oracle','rule','cny_per_hour','cold'];prices=front.pivot(index=keys,columns='price_schedule',values='full_cny')
    assert np.allclose(prices.fixed_peak,2*prices.fixed_off_peak,rtol=0,atol=1e-9)
    relative=pd.read_csv(OUT/'same-quality-frontier.csv')
    assert len(relative)==31*2*4*2 and relative[['setting','oracle','price_schedule','tolerance_pp']].duplicated().sum()==0
    assert (relative[['worst_precision_loss','worst_recall_loss']].max(axis=1)<=relative.tolerance_pp/100+1e-12).all()
    assert (relative.saving>=-1e-10).all()
    for _,g in relative.groupby(['setting','oracle','price_schedule']):
        assert (np.diff(g.sort_values('tolerance_pp').total_cny)<=1e-9).all()
    src=Path(__file__).resolve().parent
    runtime=dict(python=platform.python_version(),os=platform.system(),architecture=platform.machine(),packages={p:version(p) for p in ['numpy','scipy','scikit-learn','pandas','matplotlib','pyarrow','torch','transformers']})
    save(OUT/'verification.json',dict(complete=True,unit_tests=check.testsRun,new_unique_row_predicates=574866,real_and_reference_replays=len(df),policy_files=len(files),controlled=n_control,coverage_trials=int(cover.trials.sum()),receipt_count_with_usage=nuniq,new_missing_usage=int(new.unknown_usage.sum()),old_receipts=old['receipts'],frontier_cells=len(front),relative_frontier_cells=len(relative),vectors=vectors,runtime=runtime,source_sha256={f.name:digest(f) for f in sorted(src.glob('*.py'))}))
    print('Verified full run',len(df),'natural/rare strategy replays;',n_control,flush=True)
if __name__=='__main__':main()
