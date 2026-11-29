#!/usr/bin/env python3
"""Predeclare a small dev-only multilingual mixture screen and build paired data."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random

from analyze_saved_runs import read_jsonl, normalize, write_csv

ROOT = Path("reports/gpu/mixtures")
CONDITIONS = ["target_only", "target_plus_multilingual", "multilingual_target76",
              "multilingual_target88", "multilingual_related50"]
TARGETS = ["Arabic_UAE", "Javanese"]


def pairs(rows):
    grouped = defaultdict(dict)
    for row in rows:
        key = row["language"], row["idiom_key"]
        if row["label"] in grouped[key] and grouped[key][row["label"]] != row:
            raise ValueError(f"Conflicting duplicate: {key}")
        grouped[key][row["label"]] = row
    if any(set(p) != {"literal", "figurative"} for p in grouped.values()):
        raise ValueError("Incomplete pair")
    return {k: [v["literal"], v["figurative"]] for k, v in grouped.items()}


def build(target, seed, data):
    original = {name: read_jsonl(data / f"{target}_{seed}_{name}.jsonl")
                for name in ["target_only", "target_plus_multilingual", "target_plus_one"]}
    target_pool = pairs(original["target_only"])
    core = pairs([r for r in original["target_plus_multilingual"] if r["language"] == target])
    assert len(core) == 25 and set(core) <= set(target_pool) and len(target_pool) == 50
    assert all(core[k] == target_pool[k] for k in core), "Shared target core must have identical rows"
    extra = sorted(set(target_pool) - set(core))
    random.Random(seed).shuffle(extra)
    target_order = sorted(core) + extra
    aux = pairs([r for name in ["target_plus_multilingual", "target_plus_one"]
                 for r in original[name] if r["language"] != target])
    related = "Arabic_Syrian" if target == "Arabic_UAE" else "Sundanese"
    unrelated = sorted({k[0] for k in aux} - {related})
    assert len(unrelated) == 2
    aux_order = {}
    for language in [related] + unrelated:
        keys = sorted(k for k in aux if k[0] == language)
        random.Random(f"{seed}:{language}").shuffle(keys)
        aux_order[language] = keys
    output = {k: original[k] for k in CONDITIONS[:2]}
    for name, target_count, related_count, other_count in [
        ("multilingual_target76", 38, 6, 3),
        ("multilingual_target88", 44, 4, 1),
        ("multilingual_related50", 25, 19, 3),
    ]:
        selected = [r for k in target_order[:target_count] for r in target_pool[k]]
        for language in [related] + unrelated:
            count = related_count if language == related else other_count
            assert len(aux_order[language]) >= count
            selected.extend(r for k in aux_order[language][:count] for r in aux[k])
        # Use a deterministic order before the identical trainer shuffles each epoch.
        selected.sort(key=lambda r: (r["language"], r["idiom_key"], r["label"]))
        output[name] = selected
    return output


def make_task(target, seed, condition, stage):
    return dict(target=target, seed=seed, condition=condition, learning_rate=.0002, epochs=3,
                manifest_dir=str(ROOT / "manifests"),
                output=f"experiments/mixture_{stage}/{target}_{seed}_{condition}")


def main():
    data = Path("midi_manifests")
    destination = ROOT / "manifests"
    destination.mkdir(parents=True, exist_ok=False)
    summary = []
    config = json.loads((data / "experiment_config.json").read_text())
    for target in TARGETS:
        # Held-out text is used only for leakage checks, never example selection.
        held = [r for split in ["dev", "test"] for r in read_jsonl(data / f"{target}_{split}.jsonl")]
        held_keys = {(r["language"], r["idiom_key"]) for r in held}
        held_text = {normalize(r["sentence"]) for r in held}
        for seed in [17, 29, 43]:
            for condition, rows in build(target, seed, data).items():
                assert len(rows) == 100 and Counter(r["label"] for r in rows) == {"literal": 50, "figurative": 50}
                assert len(pairs(rows)) == 50
                assert not (set(pairs(rows)) & held_keys)
                assert not ({normalize(r["sentence"]) for r in rows} & held_text)
                assert {r["idiom_key"] for r in rows if r["language"] == target} <= set(config["splits"][target]["train"])
                path = destination / f"{target}_{seed}_{condition}.jsonl"
                if condition in CONDITIONS[:2]:
                    path.write_bytes((data / path.name).read_bytes())
                else:
                    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
                summary.append(dict(target=target, seed=seed, condition=condition, rows=len(rows),
                                    sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                    **Counter(r["language"] for r in rows)))
    write_csv(ROOT / "composition.csv", summary)
    protocol = dict(exploratory=True, test_evaluation=False, targets=TARGETS,
        screen_seed=17, validation_seeds=[29, 43], candidates=CONDITIONS[2:],
        controls=CONDITIONS[:2], learning_rate=.0002, epochs=3, batch_size=8, rank=8,
        endpoint="Epoch 3 dev sentence paired accuracy; epochs 1 and 2 diagnostic only.",
        selection="Choose one common candidate across languages by mean epoch-3 paired accuracy on seed 17; ties: mean balanced accuracy, then candidate list order. Freeze before validation.",
        validation="Compare frozen candidate with fresh target_only and original multilingual on seeds 29 and 43, separately by language and averaged. No further selection from validation seeds.",
        interpretation="Seeds validate training stability on the SAME 19 dev idioms per language; they are not an independent data holdout. No guarantee or claim of test improvement.",
        construction="Retain original 25 target core pairs, then add nested samples of original target-only pairs. Related auxiliary pool is the union of original one-auxiliary and multilingual manifests; others use original multilingual pools. All three auxiliary languages retained. 50 distinct pairs, 100 balanced rows per epoch.")
    (ROOT / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    tasks = [make_task(t, 17, c, "screen") for t in TARGETS for c in CONDITIONS]
    (ROOT / "screen_tasks.json").write_text(json.dumps(tasks, indent=2) + "\n")
    controls = [make_task(t, seed, c, "validation") for t in TARGETS for seed in [29, 43]
                for c in CONDITIONS[:2]]
    (ROOT / "validation_control_tasks.json").write_text(json.dumps(controls, indent=2) + "\n")
    print(json.dumps(dict(manifests=len(summary), screening_jobs=len(tasks), protocol=protocol), indent=2))


if __name__ == "__main__":
    main()
