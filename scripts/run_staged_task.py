#!/usr/bin/env python3
"""Dispatch the frozen two-stage experiment; fail if phase options are unsupported."""
import json
import os
from pathlib import Path
import sys

os.environ["HF_HUB_OFFLINE"]="1"
os.environ["TRANSFORMERS_OFFLINE"]="1"
os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"

from gpu_diagnostics import args_parser, main


if __name__=="__main__":
    task=json.loads(Path(sys.argv[1]).read_text())[int(os.environ["SLURM_ARRAY_TASK_ID"])]
    print(json.dumps(task),flush=True)
    argv=["train","--target",task["target"],"--seed",str(task["seed"]),
          "--conditions",task["condition"],"--learning-rates",str(task["learning_rate"]),
          "--epochs",str(task["epochs"]),"--batching",task["batching"],"--objective",task["objective"],
          "--manifest-dir",task["manifest_dir"],"--output",task["output"],"--deterministic",
          "--epoch-manifests",*task["epoch_manifests"],
          "--epoch-learning-rates",*map(str,task["epoch_learning_rates"]),
          "--reset-optimizer-epochs",*map(str,task["reset_optimizer_epochs"])]
    main(args_parser().parse_args(argv))
