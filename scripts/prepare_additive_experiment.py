#!/usr/bin/env python3
"""Freeze a dev-only, matched-budget test of retaining target-language coverage."""
from collections import Counter
import hashlib
import json
from pathlib import Path

from analyze_saved_runs import normalize, read_jsonl, write_csv
from prepare_mixture_experiment import pairs

ROOT = Path("reports/gpu/additive")
CONDITIONS = ("target_repeat150", "additive_multilingual", "additive_related", "multilingual_target_finish")
SEEDS = (17, 29, 43)


def build(target_rows, multilingual_rows, related_rows, target="Javanese"):
    core = [r for r in multilingual_rows if r["language"] == target]
    aux = [r for r in multilingual_rows if r["language"] != target]
    related = [r for r in related_rows if r["language"] != target]
    pool = pairs(target_rows)
    assert len(pool) == 50 and len(pairs(core)) == 25
    assert all(pool[k] == v for k, v in pairs(core).items())
    assert len(aux) == len(related) == len(core) == 50
    assert len({r["language"] for r in aux}) == 3
    assert {r["language"] for r in related} == {"Sundanese"}
    # Match labels at every appended index so identical shuffles also give
    # identical per-update label counts; only example/language identity changes.
    def align_labels(extra):
        groups={label:iter([r for r in extra if r["label"]==label]) for label in ("literal","figurative")}
        return [next(groups[r["label"]]) for r in core]
    aux,related=align_labels(aux),align_labels(related)
    # Identical first 100 target rows in every condition; only the last 50 differ.
    return dict(target_repeat150=target_rows + core,
                additive_multilingual=target_rows + aux,
                additive_related=target_rows + related,
                multilingual_target_finish=target_rows + aux)


def main():
    data = Path("midi_manifests")
    target = "Javanese"
    destination = ROOT / "manifests_aligned"
    destination.mkdir(parents=True, exist_ok=False)
    held = [r for split in ("dev", "test") for r in read_jsonl(data / f"{target}_{split}.jsonl")]
    held_keys = {(r["language"], r["idiom_key"]) for r in held}
    held_text = {normalize(r["sentence"]) for r in held}
    split_config = json.loads((data / "experiment_config.json").read_text())
    composition, tasks = [], []
    for seed in SEEDS:
        source = {c: read_jsonl(data / f"{target}_{seed}_{c}.jsonl")
                  for c in ("target_only", "target_plus_multilingual", "target_plus_one")}
        datasets = build(source["target_only"], source["target_plus_multilingual"], source["target_plus_one"])
        paths = {}
        for condition, rows in datasets.items():
            assert len(rows) == 150 and Counter(r["label"] for r in rows) == {"literal":75,"figurative":75}
            assert rows[:100] == source["target_only"]
            assert not (set(pairs(rows)) & held_keys)
            assert not ({normalize(r["sentence"]) for r in rows} & held_text)
            for r in rows:
                if r["language"] in split_config["splits"]:
                    assert r["idiom_key"] in split_config["splits"][r["language"]]["train"]
                assert any(r in original for original in source.values())
            path = destination / f"{target}_{seed}_{condition}.jsonl"
            path.write_text("".join(json.dumps(r, ensure_ascii=False)+"\n" for r in rows))
            paths[condition] = str(path)
            composition.append(dict(seed=seed,condition=condition,rows=len(rows),unique_pairs=len(pairs(rows)),
                target_unique_pairs=len(pairs([r for r in rows if r["language"]==target])),
                target_rows=sum(r["language"]==target for r in rows),
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),**Counter(r["language"] for r in rows)))
        for condition in CONDITIONS:
            manifests = [paths[condition]]*3
            if condition == "multilingual_target_finish":
                manifests[-1] = paths["target_repeat150"]
            tasks.append(dict(target=target,seed=seed,condition=condition,learning_rate=.0002,
                epochs=3,batching="random",objective="discriminative",manifest_dir=str(destination),
                epoch_manifests=manifests,output=f"experiments/additive_aligned/{target}_{seed}_{condition}"))
    protocol = dict(target=target,seeds=list(SEEDS),conditions=list(CONDITIONS),exploratory=True,
        test_evaluation=False,endpoint="Epoch-3 dev sentence paired accuracy, averaged across all three seeds; earlier epochs are diagnostic only.",
        primary_comparison="additive_multilingual minus target_repeat150, using the same loss, LR, batches, updates and initializations.",
        secondary_comparisons=["multilingual_target_finish vs target_repeat150 and additive_multilingual",
                               "additive_related vs target_repeat150 and additive_multilingual"],
        decision="Report every declared condition and seed. Positive transfer requires a positive mean against the matched target-only control; report seed consistency and descriptive idiom-bootstrap intervals. A single winning seed is insufficient. No test selection or evaluation.",
        loss="Candidate CE over mean-token label log probabilities",learning_rate=.0002,epochs=3,
        batch_size=8,rank=8,alpha=16,dropout=.05,weight_decay=.01,optimizer="AdamW",schedule="constant",
        rows_per_epoch=150,steps_per_epoch=19,total_updates=57,row_presentations=450,candidate_training_forwards=900,
        composition="Keep the original 50 target idiom pairs (100 rows) exactly, in original order. Append 25 original multilingual auxiliary pairs, or 25 Sundanese pairs from the original one-auxiliary manifest. The matched target-only control appends the original 25-pair target core. Align auxiliary row labels to the core label sequence, preserving order within label: identical batch indices then have identical per-update label counts in all four groups.",
        curriculum="Multilingual target finish uses additive multilingual for epochs 1/2, then the exact target-repeat150 manifest for epoch 3. Preserve optimizer state and RNG; no LR reset. Every epoch retains all 50 distinct target idioms.",
        target_presentations=dict(target_repeat150=450,additive_multilingual=300,additive_related=300,multilingual_target_finish=350),
        control_limits="Matches row/update/candidate-forward budgets, not exact prompt-token FLOPs. Target-only has more target repetition by design. Existing 100-row CE target-only is a historical target-exposure control, not the same compute budget.",
        hardware="Full NVIDIA A40 only, through Slurm; deterministic algorithms, same software and GPU allocation. Caches and checkpoints stay in the project directory.",
        leakage="Existing test text is read only for exact-overlap validation; test labels/predictions/metrics are not used to select or score recipes. Dev is repeatedly reused and results remain exploratory.")
    for name, obj in (("protocol",protocol),("tasks",tasks)):
        (ROOT/f"{name}.json").write_text(json.dumps(obj,indent=2)+"\n")
    anchors=[dict(target=target,seed=seed,condition="target_only",learning_rate=.0002,
        epochs=3,batching="random",objective="discriminative",
        output=f"experiments/additive_anchors/{target}_{seed}_target_only") for seed in SEEDS]
    (ROOT/"anchor_tasks.json").write_text(json.dumps(anchors,indent=2)+"\n")
    write_csv(ROOT/"composition.csv",composition)
    print(json.dumps(dict(tasks=len(tasks),manifests=len(composition),protocol=str(ROOT/"protocol.json"))))


if __name__ == "__main__":
    main()
