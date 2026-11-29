#!/usr/bin/env python3
"""Reconstruct label counts in actual minibatches without running a model."""
from collections import Counter
import json
from pathlib import Path
import random

from analyze_saved_runs import read_jsonl, write_csv

root = Path("reports/gpu/mixtures")
output = []
for path in sorted((root / "manifests").glob("*.jsonl")):
    rows = read_jsonl(path)
    target, seed, condition = None, None, None
    for candidate_target in ["Arabic_UAE", "Javanese"]:
        if path.stem.startswith(candidate_target + "_"):
            seed_text, condition = path.stem[len(candidate_target)+1:].split("_", 1)
            target, seed = candidate_target, int(seed_text)
            break
    assert target is not None
    rng = random.Random(seed)
    for epoch in range(1, 4):
        order = list(range(len(rows)))
        rng.shuffle(order)
        for start in range(0, len(order), 8):
            batch = [rows[i] for i in order[start:start+8]]
            counts = Counter(r["label"] for r in batch)
            output.append(dict(target=target, seed=seed, condition=condition, epoch=epoch,
                batch=start//8+1, last_batch=start+8>=len(order), rows=len(batch),
                literal=counts["literal"], figurative=counts["figurative"],
                single_label=len(counts)==1))
write_csv(root / "batch_label_counts.csv", output)
print(f"Exported {len(output)} minibatches; this is an association check, not a causal intervention.")
