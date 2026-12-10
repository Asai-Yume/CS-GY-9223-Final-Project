"""Render the two distinct outcomes without conflating test quality and query cost."""
import os
os.environ.setdefault('MPLCONFIGDIR', '/private/tmp/de-curation-mpl')
import csv
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from curation_prepare import DEST
import deepseek_smoke as s


def main():
    data = [r for r in json.loads((DEST/'summary.json').read_text()) if r['budget']==1000]
    names = {'random':'Random', 'nearest_neighbor':'Nearest neighbor',
             'cluster_bandit':'Cluster-bandit', 'query_guided':'Query-guided',
             'ai_curated_then_random':'AI100 + Random900',
             'ai_curated_then_nn':'AI100 + NN900'}
    colors = ['#64748b','#2563eb','#d97706','#0d9488','#a855f7','#be185d']
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,2,figsize=(12.5,5.8),gridspec_kw={'width_ratios':[1.1,1]})
    ax=axes[0]
    for r,color in zip(data,colors):
        x,y=100*r['test_recall_mean'],100*r['test_precision_mean']
        ax.errorbar(x,y,xerr=[[x-100*r['test_recall_min']],[100*r['test_recall_max']-x]],
                    yerr=[[y-100*r['test_precision_min']],[100*r['test_precision_max']-y]],
                    fmt='o',color=color,capsize=3,label=names[r['method']],markersize=6)
    ax.axvline(90,color='#94a3b8',linestyle='--',linewidth=1)
    ax.axhline(90,color='#94a3b8',linestyle='--',linewidth=1)
    ax.fill_between([90,100],90,100,color='#dcfce7',alpha=.7)
    ax.text(95,96,'Target',ha='center',color='#166534')
    ax.set(xlim=(45,100),ylim=(58,100),xlabel='Recall on new records (%)',
           ylabel='Precision on new records (%)',title='Standalone LR: new 20k test rows')
    ax.legend(loc='lower left',fontsize=8.5,frameon=False)
    ax=axes[1]
    labels=['Full DeepSeek']+[names[r['method']] for r in data]
    values=[1.798081]+[r['dev_mean_api_cost_cny'] for r in data]
    ax.barh(np.arange(len(labels)),values,color=['#0f172a']+colors,height=.64)
    ax.set_yticks(np.arange(len(labels)),labels)
    ax.invert_yaxis();ax.set_xlim(0,2.05)
    for i,value in enumerate(values):
        ax.text(value+.025,i,f'{value:.3f}',va='center',fontsize=9)
    ax.set(xlabel='Logical API cost (CNY; local / AI work unpriced)',
           title='Complete query: original 10k dev rows')
    fig.suptitle('Better examples improve recall; quality and payoff remain separate',fontsize=14,y=.99)
    fig.text(.5,.015,'Fixed LR: C=10, threshold=0.5; 1,000 training labels. Points = means; bars = seed ranges.\n'
             'AI variants share one curated100 seed set. Test rows receive no DeepSeek audit; right panel is development evidence.',
             ha='center',fontsize=9,color='#475569')
    fig.tight_layout(rect=[0,.085,1,.95],w_pad=3)
    fig.savefig(DEST/'curation-comparison.png',dpi=180)
    fig.savefig(DEST/'curation-comparison.pdf')
    choices=json.loads((DEST/'ai-curator-choices.json').read_text())['choices']
    packet={r['candidate_id']:r for r in s.jsonl(DEST/'curator-packet.jsonl')}
    mapping=json.loads((DEST/'curator-map.json').read_text())
    with (DEST/'ai-curated-examples.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['candidate_id','row_id','curator_label','role','reason','text'])
        writer.writeheader()
        for c in choices:
            writer.writerow({**c,'row_id':mapping[c['candidate_id']], 'text':packet[c['candidate_id']]['text']})
    print('Rendered curation-comparison.png/.pdf and100 selected examples with reasons.')


if __name__=='__main__':
    main()
