#!/usr/bin/env python3
"""Check actual repeatability, rather than assuming a determinism flag suffices."""
import json
import math
from pathlib import Path
import shutil

from analyze_saved_runs import metrics, read_jsonl, write_csv

ROOT=Path("reports/gpu/interventions")


def main():
    references=json.loads((ROOT/"factorial_tasks.json").read_text())
    repeats=json.loads((ROOT/"repeat_tasks.json").read_text())
    records=[]
    for repeat in repeats:
        reference=next(t for t in references if all(t[k]==repeat[k] for k in ("target","seed","condition","batching","objective")))
        paths=[]
        for task in (reference,repeat):
            found=list(Path(task["output"]).rglob("epochs.json"))
            assert len(found)==1 and len(json.loads(found[0].read_text()))==3, task
            paths.append(found[0].parent)
        a,b=paths
        configs=[json.loads((p/"config.json").read_text()) for p in paths]
        for key in ("train_sha256","dev_sha256","learning_rate","batching","objective","deterministic"):
            assert configs[0][key]==configs[1][key]
        same_init=(a/"initialization.json").read_bytes()==(b/"initialization.json").read_bytes()
        same_batches=[[(r["epoch"],r["step"],r["indices"]) for r in json.loads((p/"batches.json").read_text())] for p in paths]
        assert same_batches[0]==same_batches[1]
        dest=ROOT/"repeats"/str(repeat["seed"])/repeat["condition"]/f"{repeat['batching']}_{repeat['objective']}"
        dest.mkdir(parents=True,exist_ok=True)
        for name in ("config.json","epochs.json","initialization.json","batches.json"):
            shutil.copy2(b/name,dest/name)
        logs=[json.loads((p/"epochs.json").read_text()) for p in paths]
        for epoch in (1,2,3):
            predictions=[read_jsonl(p/f"epoch_{epoch}/dev_sentence_predictions.jsonl") for p in paths]
            x,y=predictions
            for i,pred in enumerate(predictions):
                assert all(math.isclose(logs[i][epoch-1][k],v,abs_tol=1e-12) for k,v in metrics(pred).items())
            assert [(r["idiom_key"],r["label"]) for r in x]==[(r["idiom_key"],r["label"]) for r in y]
            score_delta=max(abs(u["label_scores"][label]-v["label_scores"][label]) for u,v in zip(x,y) for label in ("literal","figurative"))
            records.append(dict(condition=repeat["condition"],seed=repeat["seed"],epoch=epoch,
                batching=repeat["batching"],objective=repeat["objective"],
                reference_gpu=configs[0]["environment"]["gpu"],repeat_gpu=configs[1]["environment"]["gpu"],
                same_initialization_and_rng=same_init,
                prediction_flips=sum(u["prediction"]!=v["prediction"] for u,v in zip(x,y)),
                max_absolute_score_difference=score_delta,
                loss_difference=logs[1][epoch-1]["train_loss"]-logs[0][epoch-1]["train_loss"],
                paired_difference=logs[1][epoch-1]["paired_accuracy"]-logs[0][epoch-1]["paired_accuracy"]))
            e=dest/f"epoch_{epoch}"
            e.mkdir(exist_ok=True)
            for name in ("dev_sentence_predictions.jsonl","dev_sentence_metrics.json"):
                shutil.copy2(b/f"epoch_{epoch}"/name,e/name)
    write_csv(ROOT/"repeatability.csv",records)
    print(json.dumps(records,indent=2))


if __name__=="__main__": main()
