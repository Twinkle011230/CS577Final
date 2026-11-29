#!/usr/bin/env python3
"""Export completed dev-only pilot evidence and rank common LR/epoch settings."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import shutil
import statistics

from analyze_saved_runs import metrics, read_jsonl, write_csv


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("roots", nargs="+", type=Path)
    p.add_argument("--output", type=Path, default=Path("reports/gpu/pilots"))
    args = p.parse_args()
    rows, configs = [], []
    args.output.mkdir(parents=True, exist_ok=True)
    for root in args.roots:
        for path in sorted(root.rglob("epochs.json")):
            config = json.loads(path.with_name("config.json").read_text())
            log = json.loads(path.read_text())
            if len(log) != config["epochs"]:
                raise ValueError(f"Incomplete pilot: {path}")
            configs.append(config)
            destination = args.output / config["condition"] / f'lr_{config["learning_rate"]:g}'
            destination.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path.with_name("config.json"), destination / "config.json")
            shutil.copy2(path, destination / "epochs.json")
            for row in log:
                checkpoint = path.parent / f'epoch_{row["epoch"]}'
                predictions = read_jsonl(checkpoint / "dev_sentence_predictions.jsonl")
                scores = metrics(predictions)
                assert all(math.isclose(row[k], value, abs_tol=1e-12) for k, value in scores.items())
                target = destination / checkpoint.name
                target.mkdir(exist_ok=True)
                for name in ("dev_sentence_predictions.jsonl", "dev_sentence_metrics.json"):
                    shutil.copy2(checkpoint / name, target / name)
                rows.append(row)
    assert len(configs) == 6 and len(rows) == 18, "Expected six adapters, three epochs each"
    assert {r["condition"] for r in rows} == {"target_only", "target_plus_multilingual"}
    assert len({(r["condition"], r["lr"], r["epoch"]) for r in rows}) == 18
    groups = defaultdict(list)
    for row in rows:
        groups[row["lr"], row["epoch"]].append(row)
    candidates = []
    for (lr, epoch), group in sorted(groups.items()):
        assert len(group) == 2
        candidates.append(dict(lr=lr, epoch=epoch,
            mean_dev_paired=statistics.mean(r["paired_accuracy"] for r in group),
            mean_dev_balanced=statistics.mean(r["balanced_accuracy"] for r in group),
            **{r["condition"]: r["paired_accuracy"] for r in group}))
    # Rounding avoids deciding conceptual ties using floating-point summation noise.
    selected = max(candidates, key=lambda r: (round(r["mean_dev_paired"],12),
                   round(r["mean_dev_balanced"],12), -r["epoch"], -r["lr"]))
    write_csv(args.output / "epochs.csv", rows)
    write_csv(args.output / "common_settings.csv", candidates)
    selection = dict(protocol="Mean dev paired accuracy across both matched conditions; then balanced accuracy, fewer epochs, lower LR.",
                     seed=17, target="Javanese", exploratory=True, test_evaluated=False,
                     selected=selected, fresh_control=next(r for r in candidates if r["lr"]==2e-4 and r["epoch"]==3))
    (args.output / "selection.json").write_text(json.dumps(selection, indent=2) + "\n")
    print(json.dumps(selection, indent=2))


if __name__ == "__main__":
    main()
