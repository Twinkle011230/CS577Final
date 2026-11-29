#!/usr/bin/env python3
"""Audit complete-idiom batching against both existing SFT controls."""
from collections import defaultdict
import json
from pathlib import Path
import statistics as st

from analyze_saved_runs import interval, paired, read_jsonl, write_csv
import summarize_interventions as factorial

ROOT=Path("reports/gpu/interventions")


def main():
    tasks=json.loads((ROOT/"paired_tasks.json").read_text())
    factorial.ROOT=ROOT/"paired"
    factorial.ROOT.mkdir(exist_ok=True)
    logs,final,predictions=factorial.export(tasks)
    originals=json.loads((ROOT/"factorial_tasks.json").read_text())
    results=[]
    for condition in ("target_only","target_plus_multilingual"):
        for policy in ("random","balanced","paired"):
            group=[]
            for seed in (17,29,43):
                if policy=="paired":
                    row=next(r for r in final if r["condition"]==condition and r["seed"]==seed)
                else:
                    task=next(t for t in originals if (t["condition"],t["seed"],t["batching"],t["objective"])==(condition,seed,policy,"sft"))
                    p=next(Path(task["output"]).rglob("epochs.json"))
                    row=json.loads(p.read_text())[-1]
                    predictions["Javanese",seed,condition,policy,"sft"]=read_jsonl(p.parent/"epoch_3/dev_sentence_predictions.jsonl")
                group.append(row)
            results.append(dict(condition=condition,batching=policy,
                **{k:st.mean(r[k] for r in group) for k in factorial.SCORES},
                **{f"seed_{r['seed']}":r["paired_accuracy"] for r in group}))
    effects=[]
    comparisons=[(c,policy,c,policy+"_to_paired") for c in ("target_only","target_plus_multilingual") for policy in ("random","balanced")]
    comparisons += [("target_only","paired","target_plus_multilingual","paired_multilingual_vs_matched_target")]
    for control_condition,control_policy,treatment_condition,name in comparisons:
        deltas=defaultdict(list)
        per_seed={}
        for seed in (17,29,43):
            a=predictions["Javanese",seed,treatment_condition,"paired","sft"]
            b=predictions["Javanese",seed,control_condition,control_policy,"sft"]
            pa,pb=[paired(x,[r["prediction"] for r in x]) for x in (a,b)]
            assert pa.keys()==pb.keys()
            per_seed[f"seed_{seed}_delta"]=st.mean(pa[k]-pb[k] for k in pa)
            for k in pa:deltas[k].append(pa[k]-pb[k])
        mean,low,high=interval([st.mean(v) for v in deltas.values()])
        effects.append(dict(condition=treatment_condition,comparison=name,mean_delta=mean,
            bootstrap_low=low,bootstrap_high=high,**per_seed))
    write_csv(factorial.ROOT/"summary.csv",results)
    write_csv(factorial.ROOT/"effects.csv",effects)
    print(json.dumps(dict(summary=results,effects=effects),indent=2))


if __name__=="__main__":main()
