"""Build the transfer table and paired-scale research figure from completed runs."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent / 'artifacts'
OUT = ROOT / 'toxic-b-scale-v1'
METHODS = {'random': 'Random', 'nearest_neighbor': 'NN', 'cluster_bandit': 'Cluster-bandit',
           'query_guided': 'Query-guided'}


def read(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def key(r):
    return int(r['budget']), r['execution'], float(r['gate']), float(r['audit_target'])


def summarize():
    pilot = [r for r in read(ROOT/'toxic-prompt-b-payoff-v1/seed-stability.csv') if r['rule']=='all_five_seed_means']
    selections = {'pilot': pilot, 'development': json.loads((OUT/'development-choices.json').read_text())['choices']}
    full = {r['scenario']: r for r in read(OUT/'full-baselines.csv') if r['prompt']=='B'}
    out = []
    for scenario in ('dev10k', 'holdout', 'all', 'rare1', 'rare01'):
        base = full[scenario]
        for method in METHODS:
            dest = OUT/'evaluation'/scenario/method
            policies = {key(r):r for r in read(dest/'policies.csv')}
            seeds = read(dest/'seed-means.csv')
            for source, choices in selections.items():
                for selection in choices:
                    if method!=selection['method']:
                        continue
                    budget, mode, gate, target = key(selection)
                    tolerance = int(selection['allowed_loss_pp_each'])
                    if mode=='full_scan':
                        outcome = dict(base, savings=0.,margin_cny=0., paid_rows=base['n'], census=1.,
                                       training_rows=0.,routing_rows=base['n'],audit_rows=0.,fallback_rows=0.)
                        passing = 5
                    else:
                        outcome = policies[key(selection)]
                        subset = [s for s in seeds if key(s)==key(selection)]
                        assert len(subset)==5
                        passing = sum(all(float(s[k])+tolerance/100+1e-12>=float(base[k])
                                          for k in ('precision','recall')) for s in subset)
                    record = {'scenario':scenario,'n':int(base['n']),'method':method,'selected_on':source,
                              'selection_tolerance_pp':tolerance,'budget':budget,'execution':mode,'gate':gate,'audit_target':target,
                              'seeds_meeting_tolerance':passing}
                    for k in ('api_cny','savings','margin_cny','precision','recall','paid_rows','tp','fp','fn','census',
                              'training_rows','routing_rows','audit_rows','fallback_rows'):
                        record[k]=float(outcome[k])
                    record['extra_missed']=record['fn']-int(base['fn'])
                    record['fewer_false_positives']=int(base['fp'])-record['fp']
                    for k in ('precision','recall'):
                        record['delta_'+k+'_pp']=100*(record[k]-float(base[k]))
                    out.append(record)
    with (OUT/'transfer-results.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(out[0]))
        writer.writeheader()
        writer.writerows(out)
    return out, pilot


def plot(rows, pilot):
    selected = {(r['method'],r['selected_on']):r for r in rows if r['scenario']=='holdout' and r['selection_tolerance_pp']==2}
    old = {r['method']:100*float(r['savings']) for r in pilot if int(r['allowed_loss_pp_each'])==2}
    fig,(left,right)=plt.subplots(1,2,figsize=(12.3,4.6),gridspec_kw={'width_ratios':[1.05,1]})
    fig.subplots_adjust(left=.12,right=.975,top=.755,bottom=.22,wspace=.24)
    fig.suptitle('Toxic Conversations  |  Do the API savings hold up at scale?',
                 x=.018,y=.976,ha='left',fontsize=17,fontweight='bold')
    fig.text(.019,.875,'Matched to Full DeepSeek B on each pool. Validation uses 38,642 comments held apart from both the pilot and development.',fontsize=10,color='#485057')
    for i,(method,name) in enumerate(METHODS.items()):
        a,b=old[method],100*selected[method,'pilot']['savings']
        left.barh(i-.17,a,height=.28,color='#b0bec5',label='1,200 pilot rows' if i==0 else None)
        left.barh(i+.17,b,height=.28,color='#347890',label='38,642 validation rows' if i==0 else None)
        for y,val,mark in ((i-.17,a,''),(i+.17,b,'†' if selected[method,'pilot']['seeds_meeting_tolerance']<5 else '')):
            left.text(val+.35,y,f'{val:.1f}%{mark}',va='center',fontsize=8.5)
        row=selected[method,'development']
        gain=100*row['savings']
        right.barh(i,gain,height=.46,color='#37816d' if row['seeds_meeting_tolerance']==5 else '#a67a3a')
        right.text(gain+.25,i,f"{gain:.1f}%   ·   {row['extra_missed']:.0f} more missed",va='center',fontsize=9)
    left.set_title('Settings selected on 1,200 pilot rows',loc='left',fontsize=11,pad=12)
    right.set_title('Settings selected on 10,000 development rows',loc='left',fontsize=11,pad=12)
    left.set_xlim(0,33)
    right.set_xlim(0,27)
    left.set_yticks(range(4),list(METHODS.values()))
    right.set_yticks(range(4),[])
    left.legend(loc='upper left',bbox_to_anchor=(0,-.22),ncol=2,frameon=False,fontsize=8.5,borderaxespad=0)
    for ax in (left,right):
        ax.invert_yaxis()
        ax.spines[['top','right','left']].set_visible(False)
        ax.spines['bottom'].set_color('#a1a9ab')
        ax.set_axisbelow(True)
        ax.grid(axis='x',alpha=.16)
        ax.tick_params(length=0,pad=5,labelsize=9)
        ax.set_xlabel('API savings (%)')
    fig.text(.018,.024,'Selection allowed up to a 2 percentage-point drop in each human-label metric. A dagger or ochre bar marks a validation setting that exceeded this limit in some seeds.',fontsize=8.6,color='#485057')
    for suffix in ('png','pdf'):
        fig.savefig(OUT/('scale-transfer.'+suffix),dpi=180,facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    rows,pilot=summarize()
    plot(rows,pilot)
    print(f'Saved {len(rows)} comparisons and the figure.')
