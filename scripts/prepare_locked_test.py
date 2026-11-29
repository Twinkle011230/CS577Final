#!/usr/bin/env python3
"""Freeze one common recipe and exact checkpoint paths using only dev results."""
import csv
import hashlib
import json
from pathlib import Path
import statistics as st
from prepare_longer_training import freeze

ROOT=Path("reports/gpu/interventions")


def main():
    candidates=[]
    for stage,table,tasks_file in [("factorial","final.csv","factorial_tasks.json"),
                                   ("paired","paired/final.csv","paired_tasks.json"),
                                   ("longer","longer/final.csv","longer_tasks.json")]:
        with (ROOT/table).open() as f: rows=list(csv.DictReader(f))
        for batching,objective,epoch in sorted({(r["batching"],r["objective"],int(r["epoch"])) for r in rows}):
            group=[r for r in rows if r["condition"]=="target_plus_multilingual" and
                   (r["batching"],r["objective"],int(r["epoch"]))==(batching,objective,epoch)]
            assert {int(r["seed"]) for r in group}=={17,29,43} and len(group)==3
            target_group=[r for r in rows if r["condition"]=="target_only" and
                          (r["batching"],r["objective"],int(r["epoch"]))==(batching,objective,epoch)]
            assert {int(r["seed"]) for r in target_group}=={17,29,43} and len(target_group)==3
            candidates.append(dict(recipe=f"{batching}_{objective}_ep{epoch}",batching=batching,
                objective=objective,epochs=epoch,stage=stage,tasks_file=tasks_file,
                paired_accuracy=st.mean(float(r["paired_accuracy"]) for r in group),
                balanced_accuracy=st.mean(float(r["balanced_accuracy"]) for r in group),
                target_only_paired_accuracy=st.mean(float(r["paired_accuracy"]) for r in target_group),
                target_only_balanced_accuracy=st.mean(float(r["balanced_accuracy"]) for r in target_group),
                forward_calls=100*epoch*(1 if objective=="sft" else 2)))
    assert len(candidates)==6
    ranked=sorted(candidates,key=lambda r:(-round(r["paired_accuracy"],12),
        -round(r["balanced_accuracy"],12),r["forward_calls"],r["recipe"]))
    selected=ranked[0]
    best_target=min(candidates,key=lambda r:(-round(r["target_only_paired_accuracy"],12),
        -round(r["target_only_balanced_accuracy"],12),r["forward_calls"],r["recipe"]))
    selection=dict(selected=selected,best_target_only=best_target,ranking=ranked,
        protocol_sha256=hashlib.sha256((ROOT/"final_test_protocol.json").read_bytes()).hexdigest(),
        test_evaluated_at_freeze=False)
    freeze(ROOT/"final_test_selection.json",selection)
    recipes=[selected]
    if selected["recipe"]!="random_sft_ep3":
        recipes.append(next(r for r in candidates if r["recipe"]=="random_sft_ep3"))
    both_conditions={r["recipe"] for r in recipes}
    if best_target["recipe"] not in both_conditions:recipes.append(best_target)
    tasks=[]
    for recipe in recipes:
        training_tasks=json.loads((ROOT/recipe["tasks_file"]).read_text())
        for task in training_tasks:
            if recipe["recipe"] not in both_conditions and task["condition"]!="target_only":continue
            if (task["batching"],task["objective"],task["epochs"])!=(recipe["batching"],recipe["objective"],recipe["epochs"]):continue
            paths=list(Path(task["output"]).rglob("epochs.json"))
            assert len(paths)==1
            directory=paths[0].parent
            checkpoint=directory/f"epoch_{recipe['epochs']}"
            assert (checkpoint/"adapter/adapter_model.safetensors").is_file()
            tasks.append(dict(recipe=recipe["recipe"],target=task["target"],seed=task["seed"],condition=task["condition"],
                training_config=str(directory/"config.json"),checkpoint=str(checkpoint),
                output=f"experiments/locked_test/{recipe['recipe']}/{task['seed']}/{task['condition']}"))
    freeze(ROOT/"test_tasks.json",tasks)
    print(json.dumps(dict(selection=selected,best_target_only=best_target,evaluation_tasks=len(tasks)),indent=2))


if __name__=="__main__":main()
