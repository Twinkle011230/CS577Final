#!/usr/bin/env python3
"""Verify locked test evidence and compare with original and matched baselines."""
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import shutil
import statistics as st

from analyze_saved_runs import interval,metrics,paired,read_jsonl,write_csv

ROOT=Path("reports/gpu/interventions")
SCORES=("paired_accuracy","balanced_accuracy","literal_accuracy","figurative_accuracy","macro_f1")


def main():
    tasks_path=ROOT/"test_tasks.json"
    tasks=json.loads(tasks_path.read_text())
    selection=json.loads((ROOT/"final_test_selection.json").read_text())
    selected=selection["selected"]["recipe"]
    best_target=selection["best_target_only"]["recipe"]
    results,predictions=[],{}
    for task in tasks:
        source=Path(task["output"])
        metadata=json.loads((source/"metadata.json").read_text())
        assert metadata["task"]==task and metadata["test_completed"]
        assert metadata["dev_reload"]["prediction_flips"]==0
        assert metadata["tasks_sha256"]==hashlib.sha256(tasks_path.read_bytes()).hexdigest()
        assert metadata["adapter_sha256"]==hashlib.sha256((Path(task["checkpoint"])/"adapter/adapter_model.safetensors").read_bytes()).hexdigest()
        dest=ROOT/"test"/task["recipe"]/str(task["seed"])/task["condition"]
        dest.mkdir(parents=True,exist_ok=True)
        shutil.copy2(source/"metadata.json",dest/"metadata.json")
        for split in ("dev","test"):
            pred=read_jsonl(source/f"{split}_sentence_predictions.jsonl")
            data_path=Path("midi_manifests")/f"{task['target']}_{split}.jsonl"
            data=read_jsonl(data_path)
            assert [(r["idiom_key"],r["label"]) for r in pred]==[(r["idiom_key"],r["label"]) for r in data]
            assert all(r["prediction"]==max(r["label_scores"],key=r["label_scores"].get) for r in pred)
            scores=metrics(pred)
            saved=json.loads((source/f"{split}_sentence_metrics.json").read_text())
            assert all(math.isclose(saved[k],v,abs_tol=1e-12) for k,v in scores.items())
            if split=="test":assert metadata["test_data_sha256"]==hashlib.sha256(data_path.read_bytes()).hexdigest()
            for suffix in ("predictions.jsonl","metrics.json"):
                name=f"{split}_sentence_{suffix}"
                shutil.copy2(source/name,dest/name)
            results.append(dict(recipe=task["recipe"],seed=task["seed"],condition=task["condition"],split=split,**scores))
            if split=="test":predictions[task["recipe"],task["seed"],task["condition"]]=pred
    summaries=[]
    for recipe,condition,split in sorted({(r["recipe"],r["condition"],r["split"]) for r in results}):
        group=[r for r in results if (r["recipe"],r["condition"],r["split"])==(recipe,condition,split)]
        assert {r["seed"] for r in group}=={17,29,43} and len(group)==3
        summaries.append(dict(recipe=recipe,condition=condition,split=split,
            **{k:st.mean(r[k] for r in group) for k in SCORES},
            **{f"seed_{r['seed']}":r["paired_accuracy"] for r in group}))
    effects,idiom_rows=[],[]
    controls=[("original_target_only","random_sft_ep3","target_only"),
              ("matched_target_only",selected,"target_only"),
              ("dev_selected_target_only",best_target,"target_only"),
              ("original_multilingual","random_sft_ep3","target_plus_multilingual")]
    for name,recipe,condition in controls:
        deltas=defaultdict(list)
        per_seed={}
        for seed in (17,29,43):
            a=predictions[selected,seed,"target_plus_multilingual"]
            b=predictions[recipe,seed,condition]
            pa,pb=[paired(x,[r["prediction"] for r in x]) for x in (a,b)]
            assert pa.keys()==pb.keys()
            per_seed[f"seed_{seed}_delta"]=st.mean(pa[k]-pb[k] for k in pa)
            for k in pa:deltas[k].append(pa[k]-pb[k])
        mean,low,high=interval([st.mean(v) for v in deltas.values()])
        effects.append(dict(control=name,mean_delta=mean,bootstrap_low=low,bootstrap_high=high,**per_seed))
        for (language,idiom),v in deltas.items():
            idiom_rows.append(dict(control=name,language=language,idiom_key=idiom,mean_paired_delta=st.mean(v),
                **{f"seed_{s}_delta":d for s,d in zip((17,29,43),v)}))
    review=[]
    for i,row in enumerate(read_jsonl(Path("midi_manifests/Javanese_test.jsonl"))):
        record={k:row[k] for k in ("language","idiom_key","label","sentence")}
        baseline_correct,candidate_correct=0,0
        for seed in (17,29,43):
            a=predictions["random_sft_ep3",seed,"target_only"][i]
            b=predictions[selected,seed,"target_plus_multilingual"][i]
            assert (a["idiom_key"],a["label"])==(row["idiom_key"],row["label"])
            record[f"baseline_seed_{seed}"]=a["prediction"]
            record[f"multilingual_seed_{seed}"]=b["prediction"]
            baseline_correct+=a["prediction"]==row["label"]
            candidate_correct+=b["prediction"]==row["label"]
        record.update(baseline_correct=baseline_correct,multilingual_correct=candidate_correct,
                      change=candidate_correct-baseline_correct,review_category="",reviewer_notes="")
        review.append(record)
    review.sort(key=lambda r:(r["change"],r["idiom_key"],r["label"]))
    for name,rows in [("metrics",results),("summary",summaries),("comparisons",effects),
                      ("idiom_deltas",idiom_rows),("error_review",review)]:
        write_csv(ROOT/f"test_{name}.csv",rows)
    print(json.dumps(dict(selected=selected,summary=summaries,comparisons=effects),indent=2))


if __name__=="__main__":main()
