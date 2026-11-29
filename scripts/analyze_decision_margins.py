#!/usr/bin/env python3
"""Separate decision-offset failures from within-idiom ordering failures.

Oracle thresholds below use the evaluated labels and are diagnostic upper bounds,
never deployable/calibrated performance estimates or model-selection endpoints.
"""
from collections import defaultdict
import json
from pathlib import Path
import statistics as st

from analyze_saved_runs import margin, metrics, read_jsonl, write_csv


def decompose(rows):
    pairs = defaultdict(dict)
    for row in rows:
        pairs[row["language"],row["idiom_key"]][row["label"]] = margin(row)
    assert all(set(v)=={"literal","figurative"} for v in pairs.values())
    values = sorted(set(margin(r) for r in rows))
    thresholds = [values[0]-1] + values  # literal wins ties, as in the classifier
    oracle = max(metrics(rows,["figurative" if margin(r)>t else "literal" for r in rows])["paired_accuracy"] for t in thresholds)
    gaps = [p["figurative"]-p["literal"] for p in pairs.values()]
    return dict(paired_accuracy=metrics(rows)["paired_accuracy"],
                pair_order_accuracy=st.mean(g>0 for g in gaps),
                oracle_threshold_paired=oracle,
                mean_literal_margin=st.mean(p["literal"] for p in pairs.values()),
                mean_figurative_margin=st.mean(p["figurative"] for p in pairs.values()),
                mean_within_pair_gap=st.mean(gaps),
                mean_margin=st.mean(margin(r) for r in rows))


def main():
    output=[]
    for path in sorted(Path("experiments/interventions").rglob("dev_sentence_predictions.jsonl")):
        config = json.loads(path.parent.parent.joinpath("config.json").read_text())
        output.append(dict(**{k:config[k] for k in ["target","seed","condition","batching","objective"]},
                           epoch=int(path.parent.name.split("_")[-1]),**decompose(read_jsonl(path))))
    write_csv(Path("reports/gpu/interventions/decision_margins.csv"),output)
    print(f"Decomposed {len(output)} checkpoints; oracle values are descriptive only.")


if __name__ == "__main__":
    main()
