#!/usr/bin/env python3
"""Create a static report figure from audited scores (requires matplotlib)."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("reports")
rows = list(csv.DictReader((ROOT / "analysis/condition_summary.csv").open()))
conditions = ["untuned", "target_only", "target_repetition", "target_plus_one", "target_plus_multilingual"]
labels = ["Untuned", "Target only", "Target repetition", "One auxiliary", "Multilingual"]
colors = ["#94a3b8", "#2563eb", "#0d9488", "#d97706", "#a855f7"]
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.7), sharey=True)
for ax, target, title in zip(axes, ["Arabic_UAE", "Javanese"], ["UAE Arabic · 20 idioms", "Javanese · 19 idioms"]):
    for index, (condition, color) in enumerate(zip(conditions, colors)):
        a = next(r for r in rows if (r["target"], r["condition"], r["split"], r["mode"]) == (target, condition, "test", "sentence"))
        b = next(r for r in rows if (r["target"], r["condition"], r["split"], r["mode"]) == (target, condition, "test", "dialogue"))
        mean = 100*float(a["paired_accuracy"])
        ax.bar(index-.18, mean, width=.34, color=color)
        ax.bar(index+.18, 100*float(b["paired_accuracy"]), width=.34, color=color, alpha=.35, hatch="//")
        ax.errorbar(index-.18, mean, yerr=[[mean-100*float(a["paired_min"])], [100*float(a["paired_max"])-mean]],
                    fmt="none", ecolor="#334155", capsize=3, linewidth=1)
        ax.text(index-.18, mean+3, f"{mean:.1f}", ha="center", va="bottom", fontsize=8)
    ax.set_title(title)
    ax.set_xticks(range(len(labels)), labels, rotation=30, ha="right")
    ax.set_ylim(0, 104)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=.15)
axes[0].set_ylabel("Paired accuracy (%)")
fig.suptitle("Fine-tuning helps; multilingual transfer varies by context", fontsize=14)
fig.text(.5,.02,"Solid: sentence · Hatched: dialogue · Whiskers: min–max across 3 seeds, not confidence intervals", ha="center",fontsize=9)
fig.tight_layout(rect=[0,.08,1,.93])
fig.savefig(ROOT / "paired_accuracy.png", dpi=180)
fig.savefig(ROOT / "paired_accuracy.svg")
