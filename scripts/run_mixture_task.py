#!/usr/bin/env python3
"""Dispatch one predeclared Slurm array task to the shared training implementation."""
import json
import os
from pathlib import Path
import sys

# This experiment uses the already cached, pinned checkpoint; no network lookup.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from gpu_diagnostics import args_parser, main

if __name__ == "__main__":
    task = json.loads(Path(sys.argv[1]).read_text())[int(os.environ["SLURM_ARRAY_TASK_ID"])]
    print(json.dumps(task), flush=True)
    argv = ["train", "--target", task["target"], "--seed", str(task["seed"]),
            "--conditions", task["condition"], "--learning-rates", str(task["learning_rate"]),
            "--epochs", str(task["epochs"]), "--manifest-dir", task["manifest_dir"],
            "--output", task["output"]]
    main(args_parser().parse_args(argv))
