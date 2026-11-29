#!/usr/bin/env python3
"""Plot the completed six-adapter dev pilot; requires matplotlib."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path("reports/gpu/pilots")
rows = list(csv.DictReader((root / "epochs.csv").open()))
fig, axes = plt.subplots(2, 2, figsize=(10, 6.5), sharex=True)
for col, (condition, title) in enumerate([
    ("target_only", "Target only"), ("target_plus_multilingual", "Multilingual")]):
    for lr, color in [(2e-4, "#2563eb"), (1e-4, "#d97706"), (5e-5, "#0d9488")]:
        group = sorted([r for r in rows if r["condition"] == condition and float(r["lr"]) == lr], key=lambda r: int(r["epoch"]))
        x = [int(r["epoch"]) for r in group]
        axes[0,col].plot(x, [100*float(r["paired_accuracy"]) for r in group], "o-", color=color, label=f"LR {lr:g}")
        axes[1,col].plot(x, [float(r["train_loss"]) for r in group], "o-", color=color)
    axes[0,col].set_title(title)
    axes[0,col].set_ylim(0, 100)
    axes[0,col].legend(fontsize=9)
    axes[1,col].set_xlabel("Epoch")
    axes[1,col].set_ylim(0, 2.5)
    for ax in axes[:,col]:
        ax.set_xticks([1,2,3])
        ax.grid(alpha=.2)
        ax.spines[["top", "right"]].set_visible(False)
axes[0,0].set_ylabel("Development paired accuracy (%)")
axes[1,0].set_ylabel("Mean training loss")
fig.suptitle("Development curves for six fresh Javanese adapters")
fig.text(.5,.015,"Seed 17 · 19 development idioms · Same three-epoch budget · No test evaluation", ha="center", fontsize=9)
fig.tight_layout(rect=[0,.04,1,.95])
fig.savefig(root / "learning_curves.png", dpi=180)
fig.savefig(root / "learning_curves.svg")
