#!/usr/bin/env python3
"""Slurm-only evaluation of frozen checkpoint paths, with a dev reload gate."""
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys

os.environ["HF_HUB_OFFLINE"]="1"
os.environ["TRANSFORMERS_OFFLINE"]="1"
os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"

from analyze_saved_runs import metrics,read_jsonl
from notebook_functions import load_functions


def save(directory,split,rows):
    (directory/f"{split}_sentence_predictions.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows))
    scores=metrics(rows)
    (directory/f"{split}_sentence_metrics.json").write_text(json.dumps(scores,indent=2)+"\n")
    return scores


def main(tasks_path=None, index=None, notebook_gpu=False):
    if not os.environ.get("SLURM_JOB_ID") and not notebook_gpu:raise SystemExit("Submit through Slurm or use an allocated GPU notebook")
    tasks_path=Path(tasks_path if tasks_path is not None else sys.argv[1])
    task=json.loads(tasks_path.read_text())[index if index is not None else int(os.environ["SLURM_ARRAY_TASK_ID"])]
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer,BitsAndBytesConfig,Gemma3ForConditionalGeneration
    from peft import PeftModel,prepare_model_for_kbit_training
    assert torch.cuda.is_available() and torch.cuda.device_count()==1
    gpu=torch.cuda.get_device_name()
    if not notebook_gpu:
        assert "A30" in gpu and "MIG" not in gpu,"Locked comparison requires the original full-A30 mode"
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    config=json.loads(Path(task["training_config"]).read_text())
    for key in ("target","seed","condition"):
        assert config[key]==task[key]
    assert task["recipe"]==f"{config['batching']}_{config['objective']}_ep{config['epochs']}"
    assert all(version(package)==pinned for package,pinned in config["environment"]["packages"].items())
    assert config["environment"]["gpu"]==gpu
    dtype=torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    assert config["environment"]["compute_dtype"]==str(dtype)
    source=config["environment"]["model"]
    revision=config["environment"]["expected_revision"]
    checkpoint=Path(task["checkpoint"])
    destination=Path(task["output"])
    destination.mkdir(parents=True,exist_ok=False)
    tokenizer=AutoTokenizer.from_pretrained(source,revision=revision,local_files_only=True)
    ns=load_functions(Path("CS_577.ipynb"),["example_prompt","encode_prompt","encode_labels","completion_logits","classify_rows"],
        {"torch":torch,"F":F,"LABELS":("literal","figurative"),"MAX_PROMPT_TOKENS":512})
    quant=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type="nf4",bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=dtype)
    base=Gemma3ForConditionalGeneration.from_pretrained(source,revision=revision,local_files_only=True,
        quantization_config=quant,device_map={"":0},torch_dtype=dtype,attn_implementation="sdpa")
    base.config.use_cache=False
    base=prepare_model_for_kbit_training(base,use_gradient_checkpointing=False)
    model=PeftModel.from_pretrained(base,str(checkpoint/"adapter"),is_trainable=False)
    label_ids=ns["encode_labels"](tokenizer)
    dev=read_jsonl(Path("midi_manifests")/f"{task['target']}_dev.jsonl")
    rows=ns["classify_rows"](model,tokenizer,label_ids,dev)
    save(destination,"dev",rows)
    stored=read_jsonl(checkpoint/"dev_sentence_predictions.jsonl")
    assert [(r["idiom_key"],r["label"]) for r in rows]==[(r["idiom_key"],r["label"]) for r in stored]
    check=dict(prediction_flips=sum(a["prediction"]!=b["prediction"] for a,b in zip(stored,rows)),
        max_absolute_score_difference=max(abs(a["label_scores"][l]-b["label_scores"][l]) for a,b in zip(stored,rows) for l in label_ids))
    metadata=dict(task=task,revision=revision,gpu=gpu,slurm_job_id=os.environ.get("SLURM_JOB_ID"),
        adapter_sha256=hashlib.sha256((checkpoint/"adapter/adapter_model.safetensors").read_bytes()).hexdigest(),
        training_config_sha256=hashlib.sha256(Path(task["training_config"]).read_bytes()).hexdigest(),
        notebook_sha256=hashlib.sha256(Path("CS_577.ipynb").read_bytes()).hexdigest(),
        tasks_sha256=hashlib.sha256(tasks_path.read_bytes()).hexdigest(),dev_reload=check)
    (destination/"metadata.json").write_text(json.dumps(metadata,indent=2)+"\n")
    if check["prediction_flips"]:raise RuntimeError("Dev reload changed predictions; stopped before reading/scoring test")
    test_path=Path("midi_manifests")/f"{task['target']}_test.jsonl"
    test=read_jsonl(test_path)
    predictions=ns["classify_rows"](model,tokenizer,label_ids,test)
    scores=save(destination,"test",predictions)
    metadata["test_data_sha256"]=hashlib.sha256(test_path.read_bytes()).hexdigest()
    metadata["test_completed"]=True
    (destination/"metadata.json").write_text(json.dumps(metadata,indent=2)+"\n")
    print(json.dumps(dict(task=task,dev_reload=check,test=scores)),flush=True)


if __name__=="__main__":main()
