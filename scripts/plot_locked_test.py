#!/usr/bin/env python3
"""Plot every seed for the locked comparison; retain development/test separation."""
import csv
import json
from pathlib import Path
import statistics as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT=Path("reports/gpu/interventions")


def main():
    selection=json.loads((ROOT/"final_test_selection.json").read_text())
    selected=selection["selected"]["recipe"]
    best=selection["best_target_only"]["recipe"]
    with (ROOT/"test_metrics.csv").open() as f:rows=list(csv.DictReader(f))
    groups=[("Fresh SFT\ntarget-only","random_sft_ep3","target_only","#2479A9"),
            ("Fresh SFT\nmultilingual","random_sft_ep3","target_plus_multilingual","#CF6A32"),
            ("Selected recipe\ntarget-only",selected,"target_only","#2479A9"),
            ("Selected recipe\nmultilingual",selected,"target_plus_multilingual","#CF6A32")]
    if best not in (selected,"random_sft_ep3"):
        groups.append(("Dev-tuned\ntarget-only",best,"target_only","#2479A9"))
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False})
    fig,axes=plt.subplots(1,2,figsize=(12,4.8),sharey=True)
    for ax,split in zip(axes,("dev","test")):
        for i,(label,recipe,condition,color) in enumerate(groups):
            group=sorted([r for r in rows if (r["recipe"],r["condition"],r["split"])==(recipe,condition,split)],key=lambda r:int(r["seed"]))
            assert len(group)==3
            values=[100*float(r["paired_accuracy"]) for r in group]
            mean=st.mean(values)
            ax.bar(i,mean,width=.65,color=color,alpha=.25)
            ax.plot([i-.28,i+.28],[mean,mean],color=color,lw=2)
            for j,(r,value) in enumerate(zip(group,values)):
                ax.scatter(i+(j-1)*.12,value,s=35,color=color,marker=("o","s","^")[j])
            ax.text(i,mean+3,f"{mean:.1f}",ha="center",fontsize=9)
        ax.set(title="Development" if split=="dev" else "Locked exploratory test",ylim=(0,108),
               xticks=range(len(groups)),xticklabels=[g[0] for g in groups])
        ax.tick_params(axis="x",labelsize=8)
        ax.grid(axis="y",alpha=.2)
    axes[0].set_ylabel("Paired accuracy (%)")
    fig.suptitle("Javanese sentence disambiguation — 19 idioms per split")
    fig.text(.08,-.02,f"Selected multilingual recipe: {selected}; dev-tuned target recipe: {best}.\nFresh full-A30 runs; dots: seeds 17, 29, 43; bars: means. The test split was inspected before debugging.",fontsize=9)
    fig.tight_layout()
    for extension in ("png","svg"):
        fig.savefig(ROOT/f"locked_test_comparison.{extension}",dpi=180,bbox_inches="tight")
    svg=ROOT/"locked_test_comparison.svg"
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines())+"\n")


if __name__=="__main__":main()
