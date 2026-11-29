#!/usr/bin/env python3
"""Audit every factorial checkpoint and export matched effects, without test access."""
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import shutil
import statistics as st

from analyze_saved_runs import interval, metrics, paired, read_jsonl, write_csv

ROOT = Path("reports/gpu/interventions")
KEY = ("target", "seed", "condition", "batching", "objective")
SCORES = ("paired_accuracy", "balanced_accuracy", "literal_accuracy", "figurative_accuracy")


def export(tasks):
    endpoints={t["epochs"] for t in tasks}
    assert len(endpoints)==1, "Export one fixed training horizon at a time"
    endpoint=next(iter(endpoints))
    results, predictions, initializations = [], {}, defaultdict(list)
    for task in tasks:
        paths = list(Path(task["output"]).rglob("epochs.json"))
        assert len(paths) == 1, task
        path = paths[0]
        config = json.loads(path.with_name("config.json").read_text())
        logs = json.loads(path.read_text())
        assert [r["epoch"] for r in logs] == list(range(1, task["epochs"] + 1)), task
        for field in (*KEY, "epochs", "learning_rate"):
            assert config[field] == task[field], (field, task)
        manifest = Path(task.get("manifest_dir", "midi_manifests")) / f"{task['target']}_{task['seed']}_{task['condition']}.jsonl"
        dev_path = Path("midi_manifests") / f"{task['target']}_dev.jsonl"
        for field, source in [("train_sha256", manifest), ("dev_sha256", dev_path)]:
            assert config[field] == hashlib.sha256(source.read_bytes()).hexdigest()
        assert config["deterministic"] and config["environment"]["deterministic_algorithms"]
        batches = json.loads(path.with_name("batches.json").read_text())
        train = read_jsonl(manifest)
        for epoch in range(1, task["epochs"] + 1):
            group = [b for b in batches if b["epoch"] == epoch]
            assert len(group) == 13
            assert sorted(i for b in group for i in b["indices"]) == list(range(100))
            for b in group:
                for label in ("literal", "figurative"):
                    assert b[label] == sum(train[i]["label"] == label for i in b["indices"])
                if task["batching"] in ("balanced", "paired"):
                    assert b["literal"] == b["figurative"]
                if task["batching"] == "paired":
                    keys={(train[i]["language"],train[i]["idiom_key"]) for i in b["indices"]}
                    assert len(keys)*2==len(b["indices"])
        init = json.loads(path.with_name("initialization.json").read_text())
        initializations[task["target"], task["seed"]].append(init)
        dest = ROOT / "runs" / Path(task["output"]).name
        dest.mkdir(parents=True, exist_ok=True)
        for name in ("epochs.json", "config.json", "initialization.json", "batches.json"):
            shutil.copy2(path.with_name(name), dest / name)
        for row in logs:
            checkpoint = path.parent / f"epoch_{row['epoch']}"
            pred = read_jsonl(checkpoint / "dev_sentence_predictions.jsonl")
            dev = read_jsonl(dev_path)
            assert [(r["idiom_key"], r["label"]) for r in pred] == [(r["idiom_key"], r["label"]) for r in dev]
            assert all(r["prediction"] == max(r["label_scores"], key=r["label_scores"].get) for r in pred)
            assert all(math.isclose(row[k], v, abs_tol=1e-12) for k, v in metrics(pred).items())
            checkpoint_dest = dest / checkpoint.name
            checkpoint_dest.mkdir(exist_ok=True)
            for name in ("dev_sentence_predictions.jsonl", "dev_sentence_metrics.json"):
                shutil.copy2(checkpoint / name, checkpoint_dest / name)
            results.append(row)
            if row["epoch"] == task["epochs"]:
                predictions[tuple(task[k] for k in KEY)] = pred
    init_audit = []
    for (target, seed), values in initializations.items():
        same = all(v == values[0] for v in values)
        assert same, (target, seed, "Adapter initialization/RNG differed")
        init_audit.append(dict(target=target, seed=seed, runs=len(values), identical_initialization_and_rng=same, **values[0]))
    write_csv(ROOT / "initialization_audit.csv", init_audit)
    write_csv(ROOT / "epochs.csv", results)
    final = [r for r in results if r["epoch"] == endpoint]
    write_csv(ROOT / "final.csv", final)
    stability=[]
    for condition, batching, objective in sorted({(r["condition"],r["batching"],r["objective"]) for r in results}):
        group=[r for r in results if (r["condition"],r["batching"],r["objective"])==(condition,batching,objective)]
        end=[r for r in group if r["epoch"]==endpoint]
        stability.append(dict(condition=condition,batching=batching,objective=objective,
            checkpoints=len(group),zero_recall_checkpoints=sum(min(r["literal_accuracy"],r["figurative_accuracy"])==0 for r in group),
            mean_absolute_recall_gap=st.mean(abs(r["literal_accuracy"]-r["figurative_accuracy"]) for r in group),
            final_paired_seed_stdev=st.stdev(r["paired_accuracy"] for r in end) if len(end)>1 else None))
    write_csv(ROOT / "stability.csv",stability)
    return results, final, predictions


def comparisons(final, predictions):
    by_key = {tuple(r[k] for k in KEY): r for r in final}
    effects = []
    for row in final:
        target, seed, condition, batching, objective = (row[k] for k in KEY)
        controls = []
        if batching == "balanced":
            controls.append(("batch_balance", (target, seed, condition, "random", objective)))
        if objective == "discriminative":
            controls.append(("objective", (target, seed, condition, batching, "sft")))
        if condition == "target_plus_multilingual":
            controls += [("multilingual_vs_matched_target", (target, seed, "target_only", batching, objective)),
                         ("multilingual_vs_original_target", (target, seed, "target_only", "random", "sft"))]
        for effect, key in controls:
            control = by_key[key]
            effects.append(dict(effect=effect, **{k: row[k] for k in KEY},
                **{k+"_delta": row[k]-control[k] for k in SCORES}))
    write_csv(ROOT / "paired_effects.csv", effects)
    summaries = []
    for key in sorted({(r["condition"], r["batching"], r["objective"]) for r in final}):
        group = [r for r in final if (r["condition"],r["batching"],r["objective"]) == key]
        assert {r["seed"] for r in group} == {17,29,43}
        summaries.append(dict(zip(("condition","batching","objective"),key),
            **{k: st.mean(r[k] for r in group) for k in SCORES},
            **{f"seed_{r['seed']}":r["paired_accuracy"] for r in group}))
    write_csv(ROOT / "summary.csv", summaries)
    # Resample idioms, averaging seeds inside each idiom: seeds are not new data.
    transfer = []
    for batching, objective in [("random","sft"),("balanced","sft"),("random","discriminative"),("balanced","discriminative")]:
        deltas = defaultdict(list)
        for seed in (17,29,43):
            a = predictions["Javanese", seed, "target_plus_multilingual", batching, objective]
            b = predictions["Javanese", seed, "target_only", batching, objective]
            pa, pb = [paired(x, [r["prediction"] for r in x]) for x in (a,b)]
            assert pa.keys() == pb.keys()
            for idiom in pa:
                deltas[idiom].append(pa[idiom]-pb[idiom])
        mean, low, high = interval([st.mean(v) for v in deltas.values()])
        transfer.append(dict(batching=batching, objective=objective, mean_delta=mean,
                             bootstrap_low=low, bootstrap_high=high, idioms=len(deltas)))
    write_csv(ROOT / "transfer_intervals.csv", transfer)
    candidates = [r for r in summaries if r["condition"] == "target_plus_multilingual"]
    selected = max(candidates, key=lambda r: (round(r["paired_accuracy"],12),
        round(r["balanced_accuracy"],12), r["objective"] == "sft", r["batching"] == "balanced"))
    selection = dict(selected=selected, rule=json.loads((ROOT/"protocol.json").read_text())["selection"],
                     protocol_sha256=hashlib.sha256((ROOT/"protocol.json").read_bytes()).hexdigest(),
                     test_evaluated=False)
    path = ROOT / "selection.json"
    if path.exists():
        assert json.loads(path.read_text()) == selection
    else:
        path.write_text(json.dumps(selection, indent=2)+"\n")
    print(json.dumps(dict(summary=summaries, selection=selected, transfer=transfer), indent=2))


if __name__ == "__main__":
    tasks = json.loads((ROOT / "factorial_tasks.json").read_text())
    logs, final, predictions = export(tasks)
    comparisons(final, predictions)
