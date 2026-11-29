#!/usr/bin/env python3
"""Verify dev predictions, freeze the screen winner, and export validation evidence."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import shutil
import statistics

from analyze_saved_runs import metrics, paired, read_jsonl, write_csv, interval
from prepare_mixture_experiment import ROOT, TARGETS, make_task


def export_tasks(tasks_path, stage):
    tasks = json.loads(tasks_path.read_text())
    results, predictions = [], {}
    for task in tasks:
        paths = list(Path(task["output"]).rglob("epochs.json"))
        if len(paths) != 1:
            raise ValueError(f"Expected one completed run: {task['output']}")
        path = paths[0]
        config = json.loads(path.with_name("config.json").read_text())
        log = json.loads(path.read_text())
        for field in ["target", "seed", "condition", "epochs", "learning_rate"]:
            assert config[field] == task[field], (field, path)
        manifest = Path(task["manifest_dir"]) / f"{task['target']}_{task['seed']}_{task['condition']}.jsonl"
        assert config["train_sha256"] == hashlib.sha256(manifest.read_bytes()).hexdigest()
        dev_path = Path("midi_manifests") / f"{task['target']}_dev.jsonl"
        assert config["dev_sha256"] == hashlib.sha256(dev_path.read_bytes()).hexdigest()
        assert [r["epoch"] for r in log] == [1, 2, 3]
        dest = ROOT / stage / task["target"] / str(task["seed"]) / task["condition"]
        dest.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path.with_name("config.json"), dest / "config.json")
        shutil.copy2(path, dest / "epochs.json")
        for row in log:
            checkpoint = path.parent / f"epoch_{row['epoch']}"
            pred = read_jsonl(checkpoint / "dev_sentence_predictions.jsonl")
            dev = read_jsonl(dev_path)
            assert [(r['idiom_key'], r['label']) for r in pred] == [(r['idiom_key'], r['label']) for r in dev]
            assert all(r["prediction"] == max(r["label_scores"], key=r["label_scores"].get) for r in pred)
            scores = metrics(pred)
            assert all(math.isclose(row[k], value, abs_tol=1e-12) for k, value in scores.items())
            checkpoint_dest = dest / checkpoint.name
            checkpoint_dest.mkdir(exist_ok=True)
            for name in ["dev_sentence_predictions.jsonl", "dev_sentence_metrics.json"]:
                shutil.copy2(checkpoint / name, checkpoint_dest / name)
            results.append(dict(stage=stage, **row))
            if row["epoch"] == 3:
                predictions[task["target"], task["seed"], task["condition"]] = pred
    write_csv(ROOT / f"{stage}_epochs.csv", results)
    finals = [r for r in results if r["epoch"] == 3]
    write_csv(ROOT / f"{stage}_final.csv", finals)
    return finals, predictions


def choose(finals, candidates):
    rows = []
    for condition in candidates:
        group = [r for r in finals if r["condition"] == condition]
        assert len(group) == 2 and {r["target"] for r in group} == set(TARGETS)
        assert {r["seed"] for r in group} == {17}
        rows.append(dict(condition=condition,
                         mean_paired=statistics.mean(r["paired_accuracy"] for r in group),
                         mean_balanced=statistics.mean(r["balanced_accuracy"] for r in group)))
    selected = max(rows, key=lambda r: (round(r["mean_paired"],12), round(r["mean_balanced"],12),
                                       -candidates.index(r["condition"])))
    return selected, rows


def freeze(path, content):
    if path.exists():
        assert json.loads(path.read_text()) == content, "Refusing to change a frozen selection"
    else:
        path.write_text(json.dumps(content, indent=2) + "\n")


def compare_previous_pilot():
    rows, checks = [], []
    for condition in ["target_only", "target_plus_multilingual"]:
        old = Path("reports/gpu/pilots") / condition / "lr_0.0002"
        new = ROOT / "screen/Javanese/17" / condition
        a, b = [json.loads((p / "config.json").read_text()) for p in [old, new]]
        checks.append(dict(condition=condition, same_train_hash=a["train_sha256"]==b["train_sha256"],
            same_dev_hash=a["dev_sha256"]==b["dev_sha256"],
            same_model_revision=a["environment"]["expected_revision"]==b["environment"]["expected_revision"],
            same_packages=a["environment"]["packages"]==b["environment"]["packages"],
            same_gpu_type=a["environment"]["gpu"]==b["environment"]["gpu"],
            same_dtype=a["environment"]["compute_dtype"]==b["environment"]["compute_dtype"],
            cause_isolated=False))
        for x, y in zip(json.loads((old/"epochs.json").read_text()), json.loads((new/"epochs.json").read_text())):
            rows.append(dict(condition=condition, epoch=x["epoch"], previous_paired=x["paired_accuracy"],
                current_paired=y["paired_accuracy"], previous_loss=x["train_loss"], current_loss=y["train_loss"]))
    write_csv(ROOT / "repeatability.csv", rows)
    (ROOT / "repeatability_checks.json").write_text(json.dumps(checks, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["screen", "validation"])
    args = parser.parse_args()
    protocol = json.loads((ROOT / "protocol.json").read_text())
    finals, predictions = export_tasks(ROOT / f"{args.stage}_tasks.json", args.stage)
    if args.stage == "screen":
        selected, ranking = choose(finals, protocol["candidates"])
        selection = dict(selected=selected, ranking=ranking, protocol=protocol["selection"],
                         test_evaluated=False, screening_seed=17,
                         protocol_sha256=hashlib.sha256((ROOT / "protocol.json").read_bytes()).hexdigest())
        freeze(ROOT / "selection.json", selection)
        tasks = [make_task(t, seed, c, "validation") for t in TARGETS for seed in [29, 43]
                 for c in protocol["controls"] + [selected["condition"]]]
        freeze(ROOT / "validation_tasks.json", tasks)
        compare_previous_pilot()
        print(json.dumps(selection, indent=2))
    else:
        selection = json.loads((ROOT / "selection.json").read_text())
        selected = selection["selected"]["condition"]
        summaries, comparisons, idiom_rows = [], [], []
        for target in TARGETS:
            for condition in protocol["controls"] + [selected]:
                group = [r for r in finals if r["target"] == target and r["condition"] == condition]
                assert {r["seed"] for r in group} == {29, 43} and len(group) == 2
                summaries.append(dict(target=target, condition=condition, seeds="29,43",
                    **{k: statistics.mean(r[k] for r in group) for k in ["paired_accuracy", "balanced_accuracy", "literal_accuracy", "figurative_accuracy"]},
                    **{f"paired_seed_{r['seed']}": r["paired_accuracy"] for r in group}))
            for control in protocol["controls"]:
                idiom_deltas = defaultdict(list)
                per_seed = {}
                for seed in [29, 43]:
                    candidate_rows = predictions[target, seed, selected]
                    control_rows = predictions[target, seed, control]
                    a = paired(candidate_rows, [r["prediction"] for r in candidate_rows])
                    b = paired(control_rows, [r["prediction"] for r in control_rows])
                    assert set(a) == set(b)
                    for key in a:
                        idiom_deltas[key].append(a[key] - b[key])
                        idiom_rows.append(dict(target=target, seed=seed, idiom_key=key[1],
                            candidate=selected, control=control, candidate_pair_correct=a[key],
                            control_pair_correct=b[key], delta=a[key]-b[key]))
                    per_seed[f"delta_seed_{seed}"] = statistics.mean(a[k]-b[k] for k in a)
                mean, low, high = interval([statistics.mean(v) for v in idiom_deltas.values()])
                comparisons.append(dict(target=target, candidate=selected, control=control,
                    paired_delta=mean, idiom_bootstrap_low=low, idiom_bootstrap_high=high,
                    caveat="Exploratory dev; same idioms used for screen; two seeds held fixed in bootstrap.", **per_seed))
        write_csv(ROOT / "validation_summary.csv", summaries)
        write_csv(ROOT / "validation_comparisons.csv", comparisons)
        write_csv(ROOT / "validation_idiom_deltas.csv", idiom_rows)
        aggregate = []
        for control in protocol["controls"]:
            deltas = [r[f"delta_seed_{seed}"] for r in comparisons if r["control"] == control
                      for seed in [29, 43]]
            assert len(deltas) == 4
            aggregate.append(dict(control=control, mean_paired_delta=statistics.mean(deltas),
                positive_language_seed_cases=sum(x>0 for x in deltas),
                tied_language_seed_cases=sum(x==0 for x in deltas),
                negative_language_seed_cases=sum(x<0 for x in deltas)))
        conclusion = dict(candidate=selected, seed_validation_only=True, test_evaluated=False,
                          comparisons=aggregate)
        (ROOT / "validation_conclusion.json").write_text(json.dumps(conclusion, indent=2) + "\n")
        print(json.dumps(dict(summary=summaries, comparisons=comparisons, aggregate=aggregate), indent=2))


if __name__ == "__main__":
    main()
