#!/usr/bin/env python3
"""Dispatch controlled batching/objective experiments on a Slurm worker."""
import json
import os
from pathlib import Path
import sys

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

from gpu_diagnostics import args_parser, main

if __name__ == "__main__":
    task = json.loads(Path(sys.argv[1]).read_text())[int(os.environ["SLURM_ARRAY_TASK_ID"])]
    print(json.dumps(task), flush=True)
    extra = ["--manifest-dir", task["manifest_dir"]] if "manifest_dir" in task else []
    if "epoch_manifests" in task:
        extra += ["--epoch-manifests", *task["epoch_manifests"]]
    main(args_parser().parse_args(["train", "--target", task["target"], "--seed", str(task["seed"]),
        "--conditions", task["condition"], "--learning-rates", str(task["learning_rate"]),
        "--epochs", str(task["epochs"]), "--batching", task["batching"], "--objective", task["objective"],
        "--output", task["output"], "--deterministic"] + extra))
