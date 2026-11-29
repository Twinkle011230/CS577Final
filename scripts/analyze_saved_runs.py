#!/usr/bin/env python3
"""Audit archived predictions and run dev-only calibration; no model/GPU needed."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import statistics
import unicodedata

LABELS = ("literal", "figurative")
TARGETS = ("Arabic_UAE", "Javanese")
SEEDS = (17, 29, 43)
CONDITIONS = ("target_only", "target_repetition", "target_plus_one", "target_plus_multilingual")


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def key(row):
    return row["language"], row["idiom_key"], row["label"]


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def paired(rows, predictions):
    if not rows or len(rows) != len(predictions):
        raise ValueError("One prediction is required for every row")
    pairs = defaultdict(dict)
    for row, pred in zip(rows, predictions):
        pair_key = key(row)[:2]
        if row["label"] not in LABELS or row["label"] in pairs[pair_key]:
            raise ValueError("Invalid or repeated reading")
        pairs[pair_key][row["label"]] = pred == row["label"]
    if any(set(v) != set(LABELS) for v in pairs.values()):
        raise ValueError("Incomplete idiom pair")
    return {k: int(all(v.values())) for k, v in pairs.items()}


def metrics(rows, predictions=None):
    predictions = predictions if predictions is not None else [r["prediction"] for r in rows]
    pairs = paired(rows, predictions)
    recall, f1 = {}, {}
    for label in LABELS:
        tp = sum(r["label"] == p == label for r, p in zip(rows, predictions))
        actual = sum(r["label"] == label for r in rows)
        predicted = predictions.count(label)
        recall[label] = tp / actual
        f1[label] = 2 * tp / (actual + predicted)
    return dict(literal_accuracy=recall["literal"], figurative_accuracy=recall["figurative"],
                balanced_accuracy=statistics.mean(recall.values()), macro_f1=statistics.mean(f1.values()),
                paired_accuracy=statistics.mean(pairs.values()),
                invalid_predictions=sum(p not in LABELS for p in predictions), idioms=len(pairs))


def margin(row):
    return row["label_scores"]["figurative"] - row["label_scores"]["literal"]


def predict(rows, threshold=0.0):
    # Match the notebook: literal wins ties because it is first in LABELS.
    return ["figurative" if margin(r) > threshold else "literal" for r in rows]


def select_threshold(dev):
    """Fixed grid, paired accuracy first, balanced accuracy second, closest to zero last."""
    candidates = [i / 4 for i in range(-16, 17)]
    def objective(t):
        m = metrics(dev, predict(dev, t))
        return m["paired_accuracy"], m["balanced_accuracy"], -abs(t)
    return max(candidates, key=objective)


def interval(deltas, draws=5000):
    rng = random.Random(577)
    samples = sorted(statistics.mean(rng.choices(deltas, k=len(deltas))) for _ in range(draws))
    return statistics.mean(deltas), samples[124], samples[4874]


def write_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def audit_data(root):
    config = json.loads((root / "experiment_config.json").read_text())
    checks, composition = [], []
    for target in TARGETS:
        splits = config["splits"][target]
        for a, b in [("train", "dev"), ("train", "test"), ("dev", "test")]:
            assert not set(splits[a]) & set(splits[b]), (target, a, b)
        held = read_jsonl(root / f"{target}_dev.jsonl") + read_jsonl(root / f"{target}_test.jsonl")
        assert len({key(r) for r in held}) == len(held)
        held_sentences = {normalize(r["sentence"]) for r in held}
        held_dialogues = {normalize(r["dialogue"]) for r in held if r.get("dialogue")}
        dev_rows = read_jsonl(root / f"{target}_dev.jsonl")
        test_rows = read_jsonl(root / f"{target}_test.jsonl")
        assert not {normalize(r["sentence"]) for r in dev_rows} & {normalize(r["sentence"]) for r in test_rows}
        for split in ("dev", "test"):
            rows = read_jsonl(root / f"{target}_{split}.jsonl")
            assert {r["idiom_key"] for r in rows} == set(splits[split])
            paired(rows, [r["label"] for r in rows])
        for seed in SEEDS:
            core = None
            target_only_keys = None
            for condition in CONDITIONS:
                rows = read_jsonl(root / f"{target}_{seed}_{condition}.jsonl")
                assert len(rows) == config["rows_per_epoch"] == 100
                assert Counter(r["label"] for r in rows) == {l: 50 for l in LABELS}
                assert not {normalize(r["sentence"]) for r in rows} & held_sentences
                assert not {r["idiom_key"] for r in rows} & set(splits["dev"] + splits["test"])
                assert {r["idiom_key"] for r in rows if r["language"] == target} <= set(splits["train"])
                freq = Counter(normalize(r["sentence"]) for r in rows)
                assert set(freq.values()) == ({2} if condition == "target_repetition" else {1})
                target_keys = {key(r) for r in rows if r["language"] == target}
                if condition == "target_only":
                    target_only_keys = target_keys
                elif condition == "target_repetition":
                    core = target_keys
                    assert core <= target_only_keys
                elif condition.startswith("target_plus"):
                    assert target_keys == core
                languages = Counter(r["language"] for r in rows)
                composition.append(dict(target=target, seed=seed, condition=condition,
                                        rows=len(rows), distinct_rows=len(freq), **languages))
                checks.append(dict(target=target, seed=seed, condition=condition,
                    exact_dialogue_overlap=len({normalize(r["dialogue"]) for r in rows if r.get("dialogue")} & held_dialogues)))
    return checks, composition


def analyze(root, output, duplicate_root=None, tokenization=None):
    output.mkdir(parents=True, exist_ok=True)
    data_checks, composition = audit_data(root)
    runs, files, errors, pair_rows = {}, [], [], []
    audit = dict(training_manifests=24, duplicate_prediction_files=0,
                 metric_files_verified=0, argmax_predictions_verified=0,
                 idiom_only_identical_pairs=0, paired_intervals_verified=0, data_checks=data_checks)
    for path in sorted((root / "gemma3").rglob("*_predictions.jsonl")):
        parts = path.relative_to(root / "gemma3").parts
        target, run = parts[:2]
        condition = "untuned" if run == "untuned" else parts[2]
        seed = "" if run == "untuned" else int(run)
        split, mode = path.name.removesuffix("_predictions.jsonl").split("_", 1)
        rows = read_jsonl(path)
        dataset = read_jsonl(root / f"{target}_{split}.jsonl")
        if mode == "dialogue":
            complete = {k for k in {r["idiom_key"] for r in dataset}
                        if all(r.get("dialogue") for r in dataset if r["idiom_key"] == k)}
            dataset = [r for r in dataset if r["idiom_key"] in complete]
        assert len({key(r) for r in rows}) == len(rows), path
        assert set(map(key, rows)) == set(map(key, dataset)), path
        assert all(set(r["label_scores"]) == set(LABELS) for r in rows), path
        assert all(math.isfinite(v) for r in rows for v in r["label_scores"].values()), path
        assert predict(rows) == [r["prediction"] for r in rows], path
        audit["argmax_predictions_verified"] += len(rows)
        m = metrics(rows)
        original = json.loads(path.with_name(path.name.replace("_predictions.jsonl", "_metrics.json")).read_text())
        assert all(math.isclose(m[k], original[k], abs_tol=1e-12) for k in m), path
        audit["metric_files_verified"] += 1
        if duplicate_root and split == "test":
            other = duplicate_root / path.relative_to(root / "gemma3")
            assert read_jsonl(other) == rows, other
            audit["duplicate_prediction_files"] += 1
        meta = dict(target=target, seed=seed, condition=condition, split=split, mode=mode)
        files.append(dict(**meta, **m))
        runs[target, seed, condition, split, mode] = rows
        contexts = {key(r): r for r in dataset}
        groups = defaultdict(list)
        for row in rows:
            groups[key(row)[:2]].append(row)
            context = contexts[key(row)]
            errors.append(dict(**meta, idiom_key=row["idiom_key"], label=row["label"],
                prediction=row["prediction"], correct=int(row["label"] == row["prediction"]),
                figurative_margin=margin(row), sentence=context["sentence"], dialogue=context.get("dialogue")))
        for k, group in groups.items():
            pred = {r["label"]: r["prediction"] for r in group}
            if mode == "idiom_only":
                assert group[0]["label_scores"] == group[1]["label_scores"]
                audit["idiom_only_identical_pairs"] += 1
            status = ("both_correct" if all(r["label"] == r["prediction"] for r in group)
                      else "both_wrong" if all(r["label"] != r["prediction"] for r in group)
                      else "both_" + pred["literal"])
            pair_rows.append(dict(**meta, idiom_key=k[1], outcome=status))
    assert len(files) == 104
    summary = []
    grouping = defaultdict(list)
    for row in files:
        grouping[row["target"], row["condition"], row["split"], row["mode"]].append(row)
    for (target, condition, split, mode), group in sorted(grouping.items()):
        summary.append(dict(target=target, condition=condition, split=split, mode=mode, runs=len(group),
            **{k: statistics.mean(r[k] for r in group) for k in
               ("paired_accuracy", "balanced_accuracy", "literal_accuracy", "figurative_accuracy")},
            paired_min=min(r["paired_accuracy"] for r in group), paired_max=max(r["paired_accuracy"] for r in group)))
    transfer_rows, contributions = [], []
    for target in TARGETS:
        for split, mode in [("dev", "sentence"), ("test", "sentence"), ("test", "dialogue")]:
            for transfer in CONDITIONS[2:]:
                for control in CONDITIONS[:2]:
                    deltas = defaultdict(list)
                    for seed in SEEDS:
                        a = runs[target, seed, transfer, split, mode]
                        b = runs[target, seed, control, split, mode]
                        aa, bb = paired(a, predict(a)), paired(b, predict(b))
                        assert aa.keys() == bb.keys()
                        for k in aa:
                            deltas[k].append(aa[k] - bb[k])
                    mean, low, high = interval([statistics.mean(deltas[k]) for k in sorted(deltas)])
                    transfer_rows.append(dict(target=target, split=split, mode=mode, transfer=transfer,
                        control=control, idioms=len(deltas), paired_delta=mean, lower_95=low, upper_95=high))
                    for k, values in sorted(deltas.items()):
                        contributions.append(dict(target=target, split=split, mode=mode, transfer=transfer,
                            control=control, idiom_key=k[1], mean_pair_delta=statistics.mean(values),
                            seed17=values[0], seed29=values[1], seed43=values[2]))
    original_intervals = root / "gemma3/test_paired_transfer.csv"
    if original_intervals.exists():
        with original_intervals.open() as f:
            for original in csv.DictReader(f):
                actual = next(r for r in transfer_rows if r["mode"] == "sentence" and
                              all(r[k] == original[k] for k in ("target", "split", "transfer", "control")))
                assert all(math.isclose(actual[k], float(original[k]), abs_tol=1e-12)
                           for k in ("paired_delta", "lower_95", "upper_95", "idioms"))
                audit["paired_intervals_verified"] += 1
    # Fix each threshold using ONLY that run's dev predictions, then score test once.
    calibration = []
    for target in TARGETS:
        for seed, condition in [("", "untuned")] + [(s, c) for s in SEEDS for c in CONDITIONS]:
            dev = runs[target, seed, condition, "dev", "sentence"]
            threshold = select_threshold(dev)
            for split in ("dev", "test"):
                rows = runs[target, seed, condition, split, "sentence"]
                base, calibrated = metrics(rows), metrics(rows, predict(rows, threshold))
                calibration.append(dict(target=target, seed=seed, condition=condition, split=split,
                    threshold=threshold, original_paired=base["paired_accuracy"],
                    calibrated_paired=calibrated["paired_accuracy"],
                    original_balanced=base["balanced_accuracy"], calibrated_balanced=calibrated["balanced_accuracy"],
                    flips=sum(a != b for a, b in zip(predict(rows), predict(rows, threshold)))))
    # Manual review queue: group identical test sentence errors over all 12 adapters.
    queue = []
    by_example = defaultdict(list)
    for row in errors:
        if row["split"] == "test" and row["mode"] == "sentence" and row["condition"] != "untuned":
            by_example[row["target"], row["idiom_key"], row["label"]].append(row)
    for (target, idiom, label), group in by_example.items():
        failed = [r for r in group if not r["correct"]]
        if failed:
            queue.append(dict(target=target, idiom_key=idiom, label=label, errors=len(failed), runs=len(group),
                failed_runs="; ".join(f'{r["seed"]}/{r["condition"]}' for r in failed),
                sentence=group[0]["sentence"], dialogue=group[0]["dialogue"],
                review_category="", reviewer_notes=""))
    queue.sort(key=lambda r: (-r["errors"], r["target"], r["idiom_key"], r["label"]))
    logs = []
    for path in sorted((root / "gemma3").rglob("training_log.json")):
        target, seed, condition = path.relative_to(root / "gemma3").parts[:3]
        for row in json.loads(path.read_text()):
            logs.append(dict(target=target, seed=int(seed), condition=condition, **row))
    for name, rows in [("metrics_verified", files), ("condition_summary", summary),
        ("transfer_intervals", transfer_rows), ("idiom_transfer_contributions", contributions),
        ("predictions_with_context", errors), ("pair_outcomes", pair_rows),
        ("dev_threshold_experiment", calibration), ("manual_review_queue", queue),
        ("training_composition", composition), ("training_losses", logs)]:
        write_csv(output / f"{name}.csv", rows)
    if tokenization:
        tokens = json.loads(tokenization.read_text())
        assert tokens["revision"] == (root / "gemma3/model_revision.txt").read_text().strip()
        assert set(tokens["lengths"]) == set(LABELS)
        assert all(isinstance(n, int) and n > 0 for n in tokens["lengths"].values())
        sequence_results = []
        for (target, seed, condition, split, mode), rows in sorted(runs.items(), key=str):
            guesses = [max(LABELS, key=lambda label: r["label_scores"][label] * tokens["lengths"][label]) for r in rows]
            before, after = metrics(rows), metrics(rows, guesses)
            sequence_results.append(dict(target=target, seed=seed, condition=condition, split=split, mode=mode,
                original_paired=before["paired_accuracy"], sum_paired=after["paired_accuracy"],
                original_balanced=before["balanced_accuracy"], sum_balanced=after["balanced_accuracy"],
                flips=sum(r["prediction"] != guess for r, guess in zip(rows, guesses))))
        write_csv(output / "sequence_score_experiment.csv", sequence_results)
    audit["source_sha256"] = {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                              for p in sorted(root.rglob("*.json*"))}
    (output / "audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({k: v for k, v in audit.items() if k not in ("data_checks", "source_sha256")}, indent=2))
    return summary, calibration


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("midi_manifests"))
    p.add_argument("--output", type=Path, default=Path("reports/analysis"))
    p.add_argument("--duplicate-predictions", type=Path)
    p.add_argument("--tokenization", type=Path, help="Verified label token IDs and lengths at the saved model revision")
    args = p.parse_args()
    analyze(args.data, args.output, args.duplicate_predictions, args.tokenization)
