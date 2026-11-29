#!/usr/bin/env python3
"""Plot the predeclared multilingual screen separately from seed validation."""
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path("reports/gpu/mixtures")
labels = {"target_only": "Target only", "target_plus_multilingual": "Original multilingual",
          "multilingual_target76": "76% target + 3 aux", "multilingual_target88": "88% target + 3 aux",
          "multilingual_related50": "50% target, related-heavy"}
selected = json.loads((root / "selection.json").read_text())["selected"]["condition"]
screen = list(csv.DictReader((root / "screen_final.csv").open()))
validation = list(csv.DictReader((root / "validation_final.csv").open()))
fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharey=True)
colors = {"target_only": "#64748b", "target_plus_multilingual": "#d97706",
          "multilingual_target76": "#0d9488", "multilingual_target88": "#2563eb",
          "multilingual_related50": "#9333ea"}
for col, target in enumerate(["Arabic_UAE", "Javanese"]):
    ax = axes[0, col]
    for i, condition in enumerate(labels):
        row = next(r for r in screen if r["target"] == target and r["condition"] == condition)
        value = float(row["paired_accuracy"]) * 100
        ax.bar(i, value, color=colors[condition], alpha=.85)
        ax.text(i, value+2, f"{value:.1f}", ha="center", fontsize=9)
    ax.set_xticks(range(5), [labels[c] for c in labels], rotation=25, ha="right", fontsize=8)
    ax.set_title(f"{target.replace('_', ' ')} · screening seed 17")
    ax = axes[1, col]
    conditions = ["target_only", "target_plus_multilingual", selected]
    for i, condition in enumerate(conditions):
        values = [100 * float(next(r for r in validation if r["target"] == target
                  and r["condition"] == condition and int(r["seed"]) == seed)["paired_accuracy"])
                  for seed in [29, 43]]
        mean = sum(values)/2
        ax.bar(i, mean, color=colors[condition], alpha=.55)
        ax.scatter([i-.07, i+.07], values, color=colors[condition], marker="o", zorder=3)
        ax.text(i, max(values)+2, f"mean {mean:.1f}", ha="center", fontsize=9)
    ax.set_xticks(range(3), [labels[c] for c in conditions], rotation=15, ha="right", fontsize=9)
    ax.set_title("Frozen mixture · seeds 29 and 43")
for ax in axes.flat:
    ax.set_ylim(0, 105)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.grid(axis="y", alpha=.2)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
for ax in axes[:, 0]:
    ax.set_ylabel("Dev paired accuracy (%)")
fig.suptitle("Multilingual data-mixture experiment · fixed 100 rows × 3 epochs")
fig.text(.5, .012, "19 dev idioms per language · dots are individual seeds · same dev split throughout · no new test evaluation",
         ha="center", fontsize=9)
fig.tight_layout(rect=[0,.04,1,.95])
fig.savefig(root / "mixture_results.png", dpi=180)
fig.savefig(root / "mixture_results.svg")
