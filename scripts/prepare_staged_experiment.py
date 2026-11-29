#!/usr/bin/env python3
"""Declare auxiliary-only pretraining followed by a fresh target optimizer."""
from collections import Counter
import hashlib
import json
from pathlib import Path

from analyze_saved_runs import normalize, read_jsonl, write_csv
from prepare_mixture_experiment import pairs

ROOT=Path("reports/gpu/staged")
SEEDS=(17,29,43)


def main():
    destination=ROOT/"manifests"
    destination.mkdir(parents=True,exist_ok=False)
    tasks,composition=[],[]
    held=[r for split in ("dev","test") for r in read_jsonl(f"midi_manifests/Javanese_{split}.jsonl")]
    held_keys={(r["language"],r["idiom_key"]) for r in held}
    held_text={normalize(r["sentence"]) for r in held}
    for seed in SEEDS:
        full_path=destination/f"Javanese_{seed}_full_target.jsonl"
        full_path.write_bytes(Path(f"midi_manifests/Javanese_{seed}_target_only.jsonl").read_bytes())
        full=read_jsonl(full_path)
        assert len(full)==100 and len(pairs(full))==50
        assert not(set(pairs(full)) & held_keys)
        labels=[]
        for condition,source in (("target_only","target_repeat150"),("target_plus_multilingual","additive_multilingual")):
            original=Path(f"reports/gpu/additive/manifests_aligned/Javanese_{seed}_{source}.jsonl")
            rows=read_jsonl(original)[100:]
            assert len(rows)==50 and len(pairs(rows))==25
            assert Counter(r["label"] for r in rows)=={"literal":25,"figurative":25}
            assert not(set(pairs(rows)) & held_keys)
            assert not({normalize(r["sentence"]) for r in rows+full} & held_text)
            languages={r["language"] for r in rows}
            assert languages==({"Javanese"} if condition=="target_only" else {"Arabic_Syrian","Japanese","Sundanese"})
            labels.append([r["label"] for r in rows])
            path=destination/f"Javanese_{seed}_{condition}.jsonl"
            path.write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows))
            tasks.append(dict(target="Javanese",seed=seed,condition=condition,learning_rate=.0002,
                epochs=6,batching="random",objective="discriminative",manifest_dir=str(destination),
                epoch_manifests=[str(path)]*3+[str(full_path)]*3,
                epoch_learning_rates=[.0002]*3+[.0001]*3,reset_optimizer_epochs=[4],
                output=f"experiments/staged/Javanese_{seed}_{condition}"))
            composition.append(dict(seed=seed,condition=condition,warmup_rows=50,target_stage_rows=100,
                source_manifest=str(original),source_sha256=hashlib.sha256(original.read_bytes()).hexdigest(),
                warmup_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                full_target_sha256=hashlib.sha256(full_path.read_bytes()).hexdigest(),
                **Counter(r["language"] for r in rows)))
        assert labels[0]==labels[1]
    protocol=dict(target="Javanese",seeds=list(SEEDS),conditions=["target_only","target_plus_multilingual"],
        exploratory=True,test_evaluation=False,
        rationale="Adaptive dev follow-up declared after the first two additive seeds: retaining full target coverage did not remove the multilingual deficit, and one final target-only epoch with carried optimizer state was insufficient. Test a separated auxiliary-only stage plus three full target epochs, with a fresh optimizer and lower target LR.",
        warmup="Epochs 1-3: 25 auxiliary idiom pairs (all original three auxiliary languages) versus the original 25 target-core pairs. Fifty balanced rows, seven updates per epoch; LR 2e-4.",
        target_stage="Epochs 4-6: the exact original full target-only manifest of 50 idiom pairs (100 rows) for BOTH conditions, thirteen updates per epoch. Recreate AdamW at epoch 4, discard moments, set LR 1e-4; retain adapter weights and RNG state.",
        matching="Same initialization, objective, optimizer reset, LR schedule, batch sizes and per-update label counts within seed. Warmup labels are aligned at each index. All target-stage input rows and shuffle indices match across conditions.",
        objective="Candidate CE over mean-token label scores",batch_size=8,rank=8,alpha=16,dropout=.05,
        weight_decay=.01,max_grad_norm=1.,epochs=6,row_presentations=450,total_updates=60,candidate_training_forwards=900,
        target_presentations={"target_only":450,"target_plus_multilingual":300},
        endpoint="Epoch-6 dev sentence paired accuracy, averaged over seeds 17/29/43. Earlier epochs diagnostic only; no per-seed stopping or threshold selection.",
        comparison="Primary: multilingual vs the staged target-only control. Also report the prior full-A40 100-row and 150-row CE target-only references, so a weak newly configured control cannot manufacture an overall win.",
        interpretation="The staged package jointly changes data order, optimizer reset and target learning rate relative to additive joint training; it does not isolate those changes from one another. The primary language contrast holds all of them fixed. Row multiplicities match the additive experiment, but batching by stage uses 60 rather than 57 updates.",
        hardware="Full NVIDIA A40 via Slurm, same pinned packages/model; all files stay in the project directory.",
        selection="Report both conditions and all three seeds. This is a fixed six-run follow-up, not a new test confirmation. No test evaluation or further adaptive configuration selection is part of this protocol.")
    for name,obj in (("tasks",tasks),("protocol",protocol)):
        (ROOT/f"{name}.json").write_text(json.dumps(obj,indent=2)+"\n")
    write_csv(ROOT/"composition.csv",composition)
    print(json.dumps(dict(training_runs=len(tasks),protocol=str(ROOT/"protocol.json"))))


if __name__=="__main__":main()
