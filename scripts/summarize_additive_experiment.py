#!/usr/bin/env python3
"""Verify and summarize all predeclared additive experiments, using dev only."""
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import shutil
import statistics as st

from analyze_saved_runs import interval, metrics, paired, read_jsonl, write_csv
from analyze_decision_margins import decompose
from prepare_additive_experiment import CONDITIONS, ROOT, SEEDS
from training_interventions import make_batches

SCORES = ("paired_accuracy", "balanced_accuracy", "literal_accuracy", "figurative_accuracy", "macro_f1")
ALL_CONDITIONS = (*CONDITIONS, "target_only")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    tasks = json.loads((ROOT/"tasks.json").read_text()) + json.loads((ROOT/"anchor_tasks.json").read_text())
    assert {(t["seed"],t["condition"]) for t in tasks} == {(s,c) for s in SEEDS for c in ALL_CONDITIONS}
    all_logs, predictions, inits, configs, batch_audit = [], {}, defaultdict(list), {}, []
    margin_diagnostics=[]
    checkpoints=[]
    dev_path = Path("midi_manifests/Javanese_dev.jsonl")
    dev = read_jsonl(dev_path)
    for task in tasks:
        paths = list(Path(task["output"]).rglob("epochs.json"))
        assert len(paths)==1, (task["output"], "missing or ambiguous training run")
        directory=paths[0].parent
        config=json.loads((directory/"config.json").read_text())
        logs=json.loads(paths[0].read_text())
        assert [r["epoch"] for r in logs]==[1,2,3]
        for field in ("target","seed","condition","learning_rate","epochs","batching","objective"):
            assert config[field]==task[field], (field,task)
        for field,value in dict(batch_size=8,rank=8,alpha=16,dropout=.05,weight_decay=.01,
                                max_grad_norm=1.,schedule="constant").items():
            assert config[field]==value,(field,task)
        assert config["dev_sha256"]==digest(dev_path)
        manifest_path=Path(task.get("manifest_dir","midi_manifests"))/f"Javanese_{task['seed']}_{task['condition']}.jsonl"
        assert config["train_sha256"]==digest(manifest_path)
        env=config["environment"]
        assert env["gpu"]=="NVIDIA A40" and env["gpu_total_memory_gib"]>40
        assert config["deterministic"] and env["deterministic_algorithms"]
        configs[task["seed"],task["condition"]]=config
        adapter=directory/"epoch_3/adapter"
        assert (adapter/"adapter_model.safetensors").is_file()
        checkpoints.append(dict(seed=task["seed"],condition=task["condition"],adapter=str(adapter),
                                config=str(directory/"config.json"),config_sha256=digest(directory/"config.json")))
        assert [e["path"] for e in config["epoch_manifests"]]==task.get("epoch_manifests",[str(manifest_path)]*3)
        batches=json.loads((directory/"batches.json").read_text())
        expected_rows=100 if task["condition"]=="target_only" else 150
        expected_steps=math.ceil(expected_rows/8)
        assert len(batches)==3*expected_steps
        rng=random.Random(task["seed"])
        for epoch,manifest in enumerate(config["epoch_manifests"],1):
            rows=read_jsonl(manifest["path"])
            assert manifest["sha256"]==digest(manifest["path"]) and manifest["rows"]==len(rows)==expected_rows
            expected=make_batches(rows,rng,task["batching"])
            actual=[b for b in batches if b["epoch"]==epoch]
            assert [b["indices"] for b in actual]==expected
            assert [b["step"] for b in actual]==list(range(1,expected_steps+1))
            for b in actual:
                assert math.isfinite(b["loss"])
                assert all(b[label]==sum(rows[i]["label"]==label for i in b["indices"])
                           for label in ("literal","figurative"))
            batch_audit.append(dict(seed=task["seed"],condition=task["condition"],epoch=epoch,
                updates=len(actual),rows=len(rows),target_rows=sum(r["language"]==task["target"] for r in rows),
                distinct_target_idioms=len({r["idiom_key"] for r in rows if r["language"]==task["target"]}),
                literal=sum(r["label"]=="literal" for r in rows),figurative=sum(r["label"]=="figurative" for r in rows),
                **Counter(r["language"] for r in rows)))
        init=json.loads((directory/"initialization.json").read_text())
        inits[task["seed"]].append(init)
        dest=ROOT/"runs"/Path(task["output"]).name
        dest.mkdir(parents=True,exist_ok=True)
        for name in ("config.json","epochs.json","batches.json","initialization.json"):
            shutil.copy2(directory/name,dest/name)
        for log in logs:
            epoch=log["epoch"]
            checkpoint=directory/f"epoch_{epoch}"
            pred=read_jsonl(checkpoint/"dev_sentence_predictions.jsonl")
            assert [(r["language"],r["idiom_key"],r["label"]) for r in pred]==[
                (r["language"],r["idiom_key"],r["label"]) for r in dev]
            assert all(math.isfinite(v) for r in pred for v in r["label_scores"].values())
            assert all(r["prediction"]==max(r["label_scores"],key=r["label_scores"].get) for r in pred)
            saved=json.loads((checkpoint/"dev_sentence_metrics.json").read_text())
            for k,v in metrics(pred).items():
                assert math.isclose(v,saved[k],abs_tol=1e-12) and math.isclose(v,log[k],abs_tol=1e-12)
            output=dest/f"epoch_{epoch}"
            output.mkdir(exist_ok=True)
            for name in ("dev_sentence_predictions.jsonl","dev_sentence_metrics.json"):
                shutil.copy2(checkpoint/name,output/name)
            predictions[task["seed"],task["condition"],epoch]=pred
            margin_diagnostics.append(dict(seed=task["seed"],condition=task["condition"],epoch=epoch,**decompose(pred)))
            all_logs.append(log)
    assert all(all(v==values[0] for v in values) for values in inits.values())
    environments=[c["environment"] for c in configs.values()]
    for field in ("expected_revision","packages","compute_dtype","label_ids","notebook_sha256",
                  "runner_sha256","batching_implementation_sha256","cublas_workspace"):
        assert all(e[field]==environments[0][field] for e in environments),field
    for seed in SEEDS:
        for epoch in (1,2,3):
            vectors=[]
            for condition in CONDITIONS:
                manifest=configs[seed,condition]["epoch_manifests"][epoch-1]["path"]
                vectors.append([r["label"] for r in read_jsonl(manifest)])
            assert all(v==vectors[0] for v in vectors), "Batch-label confound across main conditions"
    # The two multilingual recipes must be exact repeats before the scheduled switch.
    repeat_audit=[]
    for seed in SEEDS:
        for epoch in (1,2):
            a=predictions[seed,"additive_multilingual",epoch]
            b=predictions[seed,"multilingual_target_finish",epoch]
            max_delta=max(abs(x["label_scores"][label]-y["label_scores"][label])
                          for x,y in zip(a,b) for label in ("literal","figurative"))
            flips=sum(x["prediction"]!=y["prediction"] for x,y in zip(a,b))
            losses=[next(r["train_loss"] for r in all_logs if (r["seed"],r["condition"],r["epoch"])==(seed,c,epoch))
                    for c in ("additive_multilingual","multilingual_target_finish")]
            assert max_delta==0 and flips==0 and losses[0]==losses[1], "Curriculum did not share the initial trajectory"
            repeat_audit.append(dict(seed=seed,epoch=epoch,prediction_flips=flips,max_score_difference=max_delta,
                                     train_loss_difference=losses[1]-losses[0]))
    summary=[]
    for condition in ALL_CONDITIONS:
        for epoch in (1,2,3):
            group=[r for r in all_logs if r["condition"]==condition and r["epoch"]==epoch]
            assert len(group)==3
            summary.append(dict(condition=condition,epoch=epoch,
                **{k:st.mean(r[k] for r in group) for k in (*SCORES,"train_loss","prompt_tokens_per_epoch")},
                **{f"seed_{r['seed']}":r["paired_accuracy"] for r in group}))
    comparisons,idiom_deltas=[],[]
    contrasts=[(c,"target_repeat150") for c in CONDITIONS[1:]]+[
        ("multilingual_target_finish","additive_multilingual"),("additive_related","additive_multilingual")]
    contrasts += [(c,"target_only") for c in CONDITIONS]
    for treatment,control in contrasts:
        delta=defaultdict(list); seed_deltas={}
        for seed in SEEDS:
            a,b=[predictions[seed,c,3] for c in (treatment,control)]
            pa,pb=[paired(x,[r["prediction"] for r in x]) for x in (a,b)]
            assert pa.keys()==pb.keys()
            seed_deltas[f"seed_{seed}_delta"]=st.mean(pa[k]-pb[k] for k in pa)
            for k in pa:
                d=pa[k]-pb[k]; delta[k].append(d)
                idiom_deltas.append(dict(treatment=treatment,control=control,seed=seed,idiom_key=k[1],
                                        treatment_correct=pa[k],control_correct=pb[k],delta=d))
        mean,low,high=interval([st.mean(v) for v in delta.values()])
        comparisons.append(dict(treatment=treatment,control=control,mean_delta=mean,
            bootstrap_low=low,bootstrap_high=high,**seed_deltas))
    for name,rows in (("epochs",all_logs),("summary",summary),("comparisons",comparisons),
                      ("batch_audit",batch_audit),("curriculum_repeatability",repeat_audit),("idiom_deltas",idiom_deltas)):
        write_csv(ROOT/f"{name}.csv",rows)
    review=[]
    for index,source in enumerate(dev):
        row={k:source[k] for k in ("language","idiom_key","label","sentence")}
        for condition in ALL_CONDITIONS:
            correct=0
            for seed in SEEDS:
                pred=predictions[seed,condition,3][index]
                row[f"{condition}_seed_{seed}"]=pred["prediction"]
                correct += pred["prediction"]==source["label"]
            row[f"{condition}_correct_seeds"]=correct
        row["human_error_category"]=""
        row["human_notes"]=""
        review.append(row)
    write_csv(ROOT/"dev_error_review.csv",review)
    patterns=[]
    for condition in ALL_CONDITIONS:
        counts=Counter()
        for seed in SEEDS:
            groups=defaultdict(dict)
            for r in predictions[seed,condition,3]:
                groups[r["idiom_key"]][r["label"]]=r["prediction"]
            for p in groups.values():
                if p["literal"]=="literal" and p["figurative"]=="figurative":category="both_correct"
                elif p["literal"]==p["figurative"]:category="both_"+p["literal"]
                else:category="reversed"
                counts[category]+=1
        assert sum(counts.values())==57
        patterns.append(dict(condition=condition,**{c:counts[c] for c in ("both_correct","both_literal","both_figurative","reversed")}))
    write_csv(ROOT/"pair_patterns.csv",patterns)
    write_csv(ROOT/"decision_margins.csv",margin_diagnostics)
    write_csv(ROOT/"checkpoints.csv",checkpoints)
    hardware_reference=[]
    for seed in SEEDS:
        old_root=Path("reports/gpu/interventions/runs")/f"Javanese_{seed}_target_only_random_discriminative"
        old_init=json.loads((old_root/"initialization.json").read_text())
        same_init=old_init==inits[seed][0]
        for epoch in (1,2,3):
            old=read_jsonl(old_root/f"epoch_{epoch}/dev_sentence_predictions.jsonl")
            new=predictions[seed,"target_only",epoch]
            assert [(r["idiom_key"],r["label"]) for r in old]==[(r["idiom_key"],r["label"]) for r in new]
            hardware_reference.append(dict(seed=seed,epoch=epoch,same_initialization=same_init,
                old_full_a30_paired=metrics(old)["paired_accuracy"],new_full_a40_paired=metrics(new)["paired_accuracy"],
                prediction_flips=sum(a["prediction"]!=b["prediction"] for a,b in zip(old,new)),
                max_score_difference=max(abs(a["label_scores"][label]-b["label_scores"][label])
                    for a,b in zip(old,new) for label in ("literal","figurative"))))
    write_csv(ROOT/"hardware_reference.csv",hardware_reference)
    source_hashes={name:digest(ROOT/name) for name in ("protocol.json","tasks.json","anchor_protocol.json","anchor_tasks.json")}
    audit=dict(training_runs=len(tasks),checkpoint_metrics=len(all_logs),prediction_records=sum(map(len,predictions.values())),
        all_finite=True,metrics_recomputed=True,all_argmaxes_match=True,identical_initialization_within_seed=True,
        curriculum_prefix_exact=True,batch_label_counts_match_across_main_conditions=True,
        full_a40_only=True,test_evaluated=False,protocol_hashes=source_hashes,
        actual_runner_hashes=sorted({c["environment"]["runner_sha256"] for c in configs.values()}),
        initializer_hashes={str(s):v[0] for s,v in inits.items()})
    assert len(audit["actual_runner_hashes"])==1
    (ROOT/"audit.json").write_text(json.dumps(audit,indent=2)+"\n")
    print(json.dumps(dict(final=[r for r in summary if r["epoch"]==3],comparisons=comparisons,audit=audit),indent=2))


if __name__=="__main__":
    main()
