#!/usr/bin/env python3
"""Plot the complete additive comparison, including both target-only controls."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT=Path("reports/gpu/additive")
GROUPS=[
    ("target_only","Target-only\n100 rows", "#246EA0"),
    ("target_repeat150","Target-only\n150 rows", "#4D99B8"),
    ("additive_multilingual","Full target\n+ multilingual", "#C77827"),
    ("additive_related","Full target\n+ Sundanese", "#428A57"),
    ("multilingual_target_finish","Multilingual\n→ target finish", "#966BA6"),
]


def main():
    with (ROOT/"summary.csv").open() as f:
        rows=list(csv.DictReader(f))
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False})
    fig,(left,right)=plt.subplots(1,2,figsize=(12,4.6),gridspec_kw={"width_ratios":[1.25,1]})
    for index,(condition,label,color) in enumerate(GROUPS):
        group=sorted([r for r in rows if r["condition"]==condition],key=lambda r:int(r["epoch"]))
        assert len(group)==3
        last=group[-1]
        mean=100*float(last["paired_accuracy"])
        left.bar(index,mean,width=.65,color=color,alpha=.25)
        left.plot([index-.28,index+.28],[mean,mean],color=color,lw=2)
        for j,seed in enumerate((17,29,43)):
            left.scatter(index+(j-1)*.12,100*float(last[f"seed_{seed}"]),color=color,marker=("o","s","^")[j],s=35)
        left.text(index,mean+4,f"{mean:.1f}",ha="center",fontsize=9)
        right.plot([1,2,3],[100*float(r["paired_accuracy"]) for r in group],marker="o",color=color,label=label.replace("\n"," "))
    left.set(xticks=range(len(GROUPS)),xticklabels=[g[1] for g in GROUPS],ylabel="Dev paired accuracy (%)",
             title="Fixed endpoint: epoch 3",ylim=(0,105))
    left.tick_params(axis="x",labelsize=8)
    right.set(xticks=[1,2,3],xlabel="Epoch",ylabel="Mean dev paired accuracy (%)",ylim=(0,105),title="Training trajectories (diagnostic)")
    right.legend(loc="lower right",fontsize=8)
    for ax in (left,right):ax.grid(axis="y",alpha=.2)
    fig.suptitle("Retaining all 50 target idioms: additive language experiment")
    fig.text(.06,-.015,"Javanese sentence dev: 19 idioms; seeds 17 / 29 / 43. Candidate CE, LR 2e−4, full A40.\n150-row groups: 57 updates; 100-row reference: 39 updates. No new test evaluation; reused dev is exploratory.",fontsize=9)
    fig.tight_layout()
    for extension in ("png","svg"):
        fig.savefig(ROOT/f"additive_comparison.{extension}",dpi=180,bbox_inches="tight")
    p=ROOT/"additive_comparison.svg"
    p.write_text("\n".join(line.rstrip() for line in p.read_text().splitlines())+"\n")


if __name__=="__main__":
    main()
