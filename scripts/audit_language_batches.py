#!/usr/bin/env python3
"""Measure global versus within-language label balance in the actual updates."""
from collections import Counter,defaultdict
import json
from pathlib import Path
from analyze_saved_runs import read_jsonl,write_csv

ROOT=Path("reports/gpu/interventions")


def main():
    batches,summary=[],[]
    initializations=defaultdict(set)
    tasks=sum([json.loads((ROOT/name).read_text()) for name in ("factorial_tasks.json","paired_tasks.json")],[])
    for task in tasks:
        paths=list(Path(task["output"]).rglob("batches.json"))
        assert len(paths)==1,task
        logs=json.loads(paths[0].read_text())
        initializations[task["seed"]].add(paths[0].with_name("initialization.json").read_text())
        assert len(logs)==39,task
        data=read_jsonl(Path("midi_manifests")/f"{task['target']}_{task['seed']}_{task['condition']}.jsonl")
        totals=Counter()
        for b in logs:
            languages=defaultdict(Counter)
            idioms=Counter()
            for i in b["indices"]:
                row=data[i]
                languages[row["language"]][row["label"]]+=1
                idioms[row["language"],row["idiom_key"]]+=1
            imbalance=sum(abs(v["literal"]-v["figurative"]) for v in languages.values())
            complete=sum(v==2 for v in idioms.values())
            if task["batching"]=="paired":
                assert imbalance==0 and complete*2==len(b["indices"])
            row=dict(**{k:task[k] for k in ("seed","condition","batching","objective")},
                epoch=b["epoch"],step=b["step"],rows=len(b["indices"]),
                global_label_imbalance=abs(b["literal"]-b["figurative"]),
                within_language_label_imbalance=imbalance,complete_idiom_pairs=complete)
            batches.append(row)
            totals.update({k:row[k] for k in ("rows","global_label_imbalance","within_language_label_imbalance","complete_idiom_pairs")})
        summary.append(dict(**{k:task[k] for k in ("seed","condition","batching","objective")},**totals,
            language_imbalance_fraction=totals["within_language_label_imbalance"]/totals["rows"]))
    write_csv(ROOT/"language_batch_audit.csv",batches)
    write_csv(ROOT/"language_batch_summary.csv",summary)
    assert all(len(values)==1 for values in initializations.values()),"Initialization differs across factorial/paired-batch comparisons"
    print(f"Audited {len(batches)} actual optimizer updates across {len(tasks)} runs.")


if __name__=="__main__":main()
