#!/usr/bin/env python3
"""Render the complete factorial; show every seed rather than the best run."""
import csv
from pathlib import Path
import statistics as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT=Path("reports/gpu/interventions")
METHODS=[("random","sft"),("balanced","sft"),("random","discriminative"),("balanced","discriminative")]
LABELS=["SFT\nrandom batches","SFT\nbalanced batches","Candidate CE\nrandom batches","Candidate CE\nbalanced batches"]
CONDITIONS=["target_only","target_plus_multilingual"]
COLORS=["#2479A9","#CF6A32"]


def read(name):
    with (ROOT/name).open() as f:
        rows=list(csv.DictReader(f))
    for r in rows:
        for k in ("paired_accuracy","literal_accuracy","figurative_accuracy","balanced_accuracy"):
            r[k]=100*float(r[k])
        r["seed"]=int(r["seed"])
        r["epoch"]=int(r["epoch"])
    return rows


def save(fig,name):
    fig.savefig(ROOT/f"{name}.png",dpi=180,bbox_inches="tight")
    fig.savefig(ROOT/f"{name}.svg",bbox_inches="tight")
    svg=ROOT/f"{name}.svg"
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines())+"\n")
    plt.close(fig)


def main():
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False})
    rows=read("epochs.csv")
    finals=[r for r in rows if r["epoch"]==3]
    fig,ax=plt.subplots(figsize=(9,5))
    for ci,condition in enumerate(CONDITIONS):
        means=[]
        for mi,(batching,objective) in enumerate(METHODS):
            group=sorted([r for r in finals if (r["condition"],r["batching"],r["objective"])==(condition,batching,objective)],key=lambda r:r["seed"])
            means.append(st.mean(r["paired_accuracy"] for r in group))
            for si,r in enumerate(group):
                x=mi+(ci-.5)*.22+(si-1)*.04
                ax.scatter(x,r["paired_accuracy"],color=COLORS[ci],marker=["o","s","^"][si],alpha=.8,s=40)
                ax.annotate(str(r["seed"]),(x,r["paired_accuracy"]),xytext=(3,[5,-10,13][si]),textcoords="offset points",fontsize=7,color=COLORS[ci])
        ax.plot([mi+(ci-.5)*.22 for mi in range(4)],means,color=COLORS[ci],lw=2,label=condition.replace("target_plus_multilingual","Multilingual").replace("target_only","Target only"))
    ax.set(xticks=range(4),xticklabels=LABELS,ylim=(-3,103),ylabel="Dev paired accuracy (%)",title="Javanese: controlled training interventions")
    ax.grid(axis="y",alpha=.2)
    ax.legend(loc="lower right")
    fig.text(.125,-.03,"Points: seeds 17, 29, 43; lines: means. Same 19 dev idioms; epoch 3.\nCandidate CE uses two forwards per row; target-only controls match each recipe.",fontsize=9)
    save(fig,"factorial_accuracy")
    fig,axes=plt.subplots(2,3,figsize=(11,6),sharex=True,sharey=True)
    method_colors=["#666666","#287BA8","#C57A23","#8B4F9B"]
    for ci,condition in enumerate(CONDITIONS):
        for si,seed in enumerate((17,29,43)):
            ax=axes[ci,si]
            for mi,(batching,objective) in enumerate(METHODS):
                group=sorted([r for r in rows if (r["condition"],r["seed"],r["batching"],r["objective"])==(condition,seed,batching,objective)],key=lambda r:r["epoch"])
                ax.plot([r["epoch"] for r in group],[r["paired_accuracy"] for r in group],marker="o",color=method_colors[mi],label=LABELS[mi].replace("\n"," / "))
            ax.set(title=f"{'Target only' if ci==0 else 'Multilingual'} — seed {seed}",xticks=[1,2,3],ylim=(-3,103))
            ax.grid(alpha=.2)
            if si==0: ax.set_ylabel("Paired accuracy (%)")
            if ci==1: ax.set_xlabel("Epoch")
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="lower center",ncol=2,bbox_to_anchor=(.5,-.05))
    fig.tight_layout()
    save(fig,"factorial_epochs")
    if (ROOT/"longer/epochs.csv").is_file():
        duration=read("longer/epochs.csv")
        fig,axes=plt.subplots(1,3,figsize=(11,3.8),sharey=True)
        for ax,seed in zip(axes,(17,29,43)):
            for ci,condition in enumerate(CONDITIONS):
                group=sorted([r for r in duration if r["seed"]==seed and r["condition"]==condition],key=lambda r:r["epoch"])
                ax.plot([r["epoch"] for r in group],[r["paired_accuracy"] for r in group],color=COLORS[ci],marker="o",label="Target only" if ci==0 else "Multilingual")
            ax.axvline(3,color="gray",ls=":",alpha=.7)
            ax.set(title=f"Seed {seed}",xlabel="Epoch",xticks=range(1,7),ylim=(-3,103))
            ax.grid(alpha=.2)
        axes[0].set_ylabel("Dev paired accuracy (%)")
        axes[-1].legend(loc="lower right")
        fig.suptitle("Frozen candidate CE / random-batch recipe: 3 to 6 epochs")
        fig.tight_layout()
        fig.text(.08,-.04,"Epoch 6 is the predeclared endpoint. Vertical line: original three-epoch budget.",fontsize=9)
        save(fig,"longer_epochs")


if __name__=="__main__": main()
