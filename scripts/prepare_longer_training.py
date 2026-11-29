#!/usr/bin/env python3
"""Freeze a six-epoch follow-up using the complete factorial's selection rule."""
import json
from pathlib import Path

ROOT=Path("reports/gpu/interventions")


def freeze(path,value):
    if path.exists():
        assert json.loads(path.read_text())==value
    else:
        path.write_text(json.dumps(value,indent=2)+"\n")


def main():
    # Do not choose the method from an early seed or incomplete array.
    selection=json.loads((ROOT/"selection.json").read_text())
    recipe=selection["selected"]
    tasks=[]
    for seed in (17,29,43):
        for condition in ("target_only","target_plus_multilingual"):
            tasks.append(dict(target="Javanese",seed=seed,condition=condition,
                learning_rate=.0002,epochs=6,batching=recipe["batching"],objective=recipe["objective"],
                output=f"experiments/longer_training/Javanese_{seed}_{condition}"))
    freeze(ROOT/"longer_tasks.json",tasks)
    freeze(ROOT/"longer_selection.json",dict(factorial_selection=selection,epochs=6,
        protocol="longer_protocol.json",test_evaluated=False))
    print(json.dumps(tasks,indent=2))


if __name__=="__main__": main()
