"""Plot original matched runs and the separate audit-randomness diagnostic."""
import os
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/de-routing-mpl')
import csv
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from confidence_routing import DEST, CURATION


def main():
    summary=json.loads((DEST/'summary.json').read_text())
    old=json.loads((CURATION/'results.json').read_text())['records']
    old=[r for r in old if r['method']=='nearest_neighbor' and r['budget']==1000]
    train=np.mean([r['training_api_cost_cny'] for r in old])
    old_total=np.mean([r['audit']['logical_api_cost_cny'] for r in old])
    selected=[next(r for r in summary if r['method']=='nearest_neighbor' and r['budget']==1000 and r['threshold']==t) for t in [.1,.05,.01]]
    labels=['Full scan','Original proxy','Gate 0.1','Gate 0.05','Gate 0.01']
    stages={'Training':[0,train]+[r['mean_training_cost_cny'] for r in selected],
            'Routed / full scan':[1.798081,0]+[r['mean_routing_cost_cny'] for r in selected],
            'Audit':[0,old_total-train]+[r['mean_audit_cost_cny'] for r in selected]}
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,ax=plt.subplots(1,2,figsize=(12,5.6))
    bottom=np.zeros(5)
    for (name,values),color in zip(stages.items(),['#64748b','#2563eb','#f59e0b']):
        ax[0].bar(labels,values,bottom=bottom,label=name,color=color)
        bottom+=np.array(values)
    for i,value in enumerate(bottom):ax[0].text(i,value+.025,f'{value:.3f}',ha='center',fontsize=9)
    ax[0].set(ylim=(0,2.05),ylabel='API cost (CNY)',title='Original five paired runs: stage costs')
    ax[0].tick_params(axis='x',rotation=15);ax[0].legend(frameon=False,fontsize=9)
    with (DEST/'audit-randomness-runs.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
    policies=['original_proxy','0.1','0.05','0.01']
    groups=[[float(r['api_cost_cny']) for r in rows if r['policy']==p] for p in policies]
    ax[1].boxplot(groups,labels=['Original proxy','Gate 0.1','Gate 0.05','Gate 0.01'],showmeans=True)
    ax[1].axhline(1.798081,color='#475569',linestyle='--',label='Full scan')
    for i,values in enumerate(groups,1):ax[1].text(i,max(values)+.055,f'mean {np.mean(values):.3f}',ha='center',fontsize=9)
    ax[1].set(ylim=(.9,1.98),ylabel='API cost (CNY)',title='Same five models, 20 audit draws each')
    ax[1].tick_params(axis='x',rotation=15);ax[1].legend(frameon=False,fontsize=9,loc='lower left')
    fig.suptitle('Score routing can reduce audit cost; a cutoff needs validation',fontsize=14)
    fig.text(.5,.015,'Development 10k /1% pool; NN training budget1,000. Same audit bounds and quality targets.\n'
             'Left: original audit draws. Right: cost-randomness diagnostic, not independent datasets. Local compute unpriced.',ha='center',fontsize=9,color='#475569')
    fig.tight_layout(rect=[0,.09,1,.94])
    fig.savefig(DEST/'confidence-routing-comparison.png',dpi=180)
    fig.savefig(DEST/'confidence-routing-comparison.pdf')
    print('Saved confidence routing figures.')


if __name__=='__main__':main()
