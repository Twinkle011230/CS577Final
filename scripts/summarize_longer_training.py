#!/usr/bin/env python3
"""Audit the fixed six-epoch follow-up and compare with matched controls."""
from collections import defaultdict
import json
from pathlib import Path
import statistics as st

from analyze_saved_runs import interval, paired, read_jsonl, write_csv
import summarize_interventions as factorial

ROOT=Path("reports/gpu/interventions")


def main():
    tasks=json.loads((ROOT/"longer_tasks.json").read_text())
    factorial.ROOT=ROOT/"longer"
    factorial.ROOT.mkdir(exist_ok=True)
    logs,final,predictions=factorial.export(tasks)
    comparisons,repeats,summaries=[],[],[]
    first_tasks=json.loads((ROOT/"factorial_tasks.json").read_text())
    for task in tasks:
        reference=next(t for t in first_tasks if all(t[k]==task[k] for k in factorial.KEY))
        directories=[next(Path(t["output"]).rglob("epochs.json")).parent for t in (reference,task)]
        old,new=directories
        init_same=(old/"initialization.json").read_bytes()==(new/"initialization.json").read_bytes()
        old_logs,new_logs=[json.loads((p/"epochs.json").read_text()) for p in directories]
        for epoch in (1,2,3):
            a,b=[read_jsonl(p/f"epoch_{epoch}/dev_sentence_predictions.jsonl") for p in directories]
            assert [(r["idiom_key"],r["label"]) for r in a]==[(r["idiom_key"],r["label"]) for r in b]
            repeats.append(dict(seed=task["seed"],condition=task["condition"],epoch=epoch,
                same_initialization=init_same,prediction_flips=sum(x["prediction"]!=y["prediction"] for x,y in zip(a,b)),
                max_absolute_score_difference=max(abs(x["label_scores"][l]-y["label_scores"][l]) for x,y in zip(a,b) for l in ("literal","figurative")),
                train_loss_difference=new_logs[epoch-1]["train_loss"]-old_logs[epoch-1]["train_loss"]))
        x,y=new_logs[2],new_logs[5]
        comparisons.append(dict(seed=task["seed"],condition=task["condition"],
            epoch3_paired=x["paired_accuracy"],epoch6_paired=y["paired_accuracy"],
            **{k+"_change":y[k]-x[k] for k in factorial.SCORES}))
    for condition in ("target_only","target_plus_multilingual"):
        for epoch in range(1,7):
            group=[r for r in logs if r["condition"]==condition and r["epoch"]==epoch]
            summaries.append(dict(condition=condition,epoch=epoch,
                **{k:st.mean(r[k] for r in group) for k in factorial.SCORES},
                **{f"seed_{r['seed']}":r["paired_accuracy"] for r in group}))
    transfer=[]
    for control_name in ("matched_epoch6_target","original_epoch3_target"):
        deltas=defaultdict(list)
        per_seed={}
        for task in tasks:
            if task["condition"]!="target_plus_multilingual": continue
            a=predictions[tuple(task[k] for k in factorial.KEY)]
            if control_name=="matched_epoch6_target":
                b=predictions[task["target"],task["seed"],"target_only",task["batching"],task["objective"]]
            else:
                ref=next(t for t in first_tasks if t["seed"]==task["seed"] and t["condition"]=="target_only" and t["batching"]=="random" and t["objective"]=="sft")
                directory=next(Path(ref["output"]).rglob("epochs.json")).parent
                b=read_jsonl(directory/"epoch_3/dev_sentence_predictions.jsonl")
            pa,pb=[paired(x,[r["prediction"] for r in x]) for x in (a,b)]
            assert pa.keys()==pb.keys()
            per_seed[f"seed_{task['seed']}_delta"]=st.mean(pa[k]-pb[k] for k in pa)
            for k in pa:deltas[k].append(pa[k]-pb[k])
        mean,low,high=interval([st.mean(v) for v in deltas.values()])
        transfer.append(dict(control=control_name,mean_delta=mean,bootstrap_low=low,bootstrap_high=high,**per_seed))
    for name,rows in [("epoch3_repeatability",repeats),("duration_effects",comparisons),("summary",summaries),("transfer_intervals",transfer)]:
        write_csv(factorial.ROOT/f"{name}.csv",rows)
    print(json.dumps(dict(final=[r for r in summaries if r["epoch"]==6],transfer=transfer,
        repeat_prediction_flips=sum(r["prediction_flips"] for r in repeats)),indent=2))


if __name__=="__main__": main()
