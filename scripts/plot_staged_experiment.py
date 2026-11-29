#!/usr/bin/env python3
"""Plot all predeclared staged dev endpoints and training trajectories."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path('reports/gpu/staged')


def main():
    with (ROOT/'summary.csv').open() as f:rows=list(csv.DictReader(f))
    with Path('reports/gpu/additive/summary.csv').open() as f:prior=list(csv.DictReader(f))
    groups=[('target_only','Staged target-only','#246EA0',rows,6),
            ('target_plus_multilingual','Staged multilingual','#C77827',rows,6),
            ('target_only','Prior target-only\n100 rows','#4D99B8',prior,3),
            ('target_repeat150','Prior target-only\n150 rows','#428A57',prior,3)]
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,(left,right)=plt.subplots(1,2,figsize=(12,4.6))
    for index,(c,label,color,data,epoch) in enumerate(groups):
        r=next(r for r in data if r['condition']==c and int(r['epoch'])==epoch)
        mean=100*float(r['paired_accuracy'])
        left.bar(index,mean,width=.65,color=color,alpha=.25)
        left.plot([index-.28,index+.28],[mean,mean],color=color,lw=2)
        for j,seed in enumerate((17,29,43)):
            left.scatter(index+(j-1)*.12,100*float(r[f'seed_{seed}']),color=color,marker=('o','s','^')[j],s=35)
        left.text(index,mean+4,f'{mean:.1f}',ha='center')
        if data is rows:
            values=sorted([x for x in rows if x['condition']==c],key=lambda x:int(x['epoch']))
            right.plot(range(1,7),[100*float(x['paired_accuracy']) for x in values],marker='o',color=color,label=label)
        else:right.axhline(mean,color=color,ls='--',alpha=.7,label=label.replace('\n',' '))
    left.set(xticks=range(4),xticklabels=[g[1] for g in groups],ylabel='Dev paired accuracy (%)',ylim=(0,105),title='Fixed final checkpoints; all three seeds')
    left.tick_params(axis='x',labelsize=8)
    right.axvline(3.5,color='#777777',ls=':')
    right.text(3.55,101,'Fresh AdamW; target LR 1e−4',fontsize=8,va='top')
    right.set(xticks=range(1,7),xlabel='Epoch (1–3 warmup; 4–6 full target)',ylabel='Mean dev paired accuracy (%)',ylim=(0,105),title='Staged trajectories (diagnostic)')
    right.legend(loc='lower right',fontsize=8)
    for ax in (left,right):ax.grid(axis='y',alpha=.2)
    fig.suptitle('Separate auxiliary pretraining, then full target-language training')
    fig.text(.06,-.015,'Javanese sentence dev: 19 idioms; seeds 17 / 29 / 43; candidate CE; full A40.\nStaged methods: identical 60-update budget and LR/reset schedule. Exploratory reused dev; no new test evaluation.',fontsize=9)
    fig.tight_layout()
    for ext in ('png','svg'):fig.savefig(ROOT/f'staged_comparison.{ext}',dpi=180,bbox_inches='tight')
    p=ROOT/'staged_comparison.svg'
    p.write_text('\n'.join(x.rstrip() for x in p.read_text().splitlines())+'\n')


if __name__=='__main__':main()
