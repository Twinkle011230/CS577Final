#!/usr/bin/env python3
"""Verify the tracked experiment evidence without loading models or using a GPU."""
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path

from analyze_saved_runs import metrics,read_jsonl

ROOT=Path("reports/gpu/interventions")


def check(path):
    rows=read_jsonl(path)
    assert len(rows)==38
    assert all(set(r["label_scores"])=={"literal","figurative"} for r in rows)
    assert all(math.isfinite(v) for r in rows for v in r["label_scores"].values())
    assert all(r["prediction"]==max(r["label_scores"],key=r["label_scores"].get) for r in rows)
    saved=json.loads(path.with_name(path.name.replace("predictions.jsonl","metrics.json")).read_text())
    assert all(math.isclose(saved[k],v,abs_tol=1e-12) for k,v in metrics(rows).items())
    return len(rows)


def main():
    stages={"runs":(24,72),"paired/runs":(6,18),"longer/runs":(6,36),"repeats":(3,9)}
    counts,initializations={},defaultdict(set)
    total_rows=0
    for directory,(expected_runs,expected_checkpoints) in stages.items():
        paths=list((ROOT/directory).rglob("dev_sentence_predictions.jsonl"))
        configs=list((ROOT/directory).rglob("config.json"))
        assert len(paths)==expected_checkpoints and len(configs)==expected_runs,directory
        for path in configs:
            config=json.loads(path.read_text())
            assert config["deterministic"] and config["environment"]["deterministic_algorithms"]
            gpu=config["environment"]["gpu"]
            assert ("MIG" in gpu)==(directory=="repeats")
            initializations[config["seed"]].add(path.with_name("initialization.json").read_text())
        total_rows+=sum(check(p) for p in paths)
        counts[directory]=dict(training_runs=len(configs),checkpoint_metrics=len(paths))
    assert all(len(v)==1 for v in initializations.values())
    tasks=json.loads((ROOT/"test_tasks.json").read_text())
    selection=json.loads((ROOT/"final_test_selection.json").read_text())
    assert selection["protocol_sha256"]==hashlib.sha256((ROOT/"final_test_protocol.json").read_bytes()).hexdigest()
    metadata=list((ROOT/"test").rglob("metadata.json"))
    test_paths=list((ROOT/"test").rglob("*_sentence_predictions.jsonl"))
    assert len(metadata)==len(tasks) and len(test_paths)==2*len(tasks)
    for path in metadata:
        record=json.loads(path.read_text())
        assert record["tasks_sha256"]==hashlib.sha256((ROOT/"test_tasks.json").read_bytes()).hexdigest()
        assert record["test_completed"] and record["dev_reload"]["prediction_flips"]==0
        assert record["dev_reload"]["max_absolute_score_difference"]==0
    total_rows+=sum(check(p) for p in test_paths)
    result=dict(training_stages=counts,primary_training_runs=36,bridge_runs=3,
        training_checkpoint_metrics=135,locked_test_adapters=len(tasks),
        reload_and_test_metrics=len(test_paths),total_metric_files=135+len(test_paths),
        prediction_rows_checked=total_rows,all_scores_finite=True,all_argmaxes_match=True,
        identical_initialization_within_seed=True,exact_dev_reload_for_all_test_adapters=True)
    (ROOT/"completion_audit.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))


if __name__=="__main__":main()
