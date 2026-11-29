#!/usr/bin/env python3
"""Check all archived adapters for distinct, finite, nonzero language LoRA weights."""
import hashlib
import json
from pathlib import Path
import numpy as np
from safetensors.numpy import load_file

root = Path("midi_manifests/gemma3")
results = []
for path in sorted(root.rglob("adapter_model.safetensors")):
    config = json.loads(path.with_name("adapter_config.json").read_text())
    assert config["base_model_name_or_path"] == "google/gemma-3-4b-it"
    assert config["r"] == 8 and config["lora_alpha"] == 16
    weights = load_file(path)
    assert all("vision_tower" not in k and "lora_" in k for k in weights)
    assert all(np.isfinite(v).all() for v in weights.values())
    b = [v for k, v in weights.items() if "lora_B" in k]
    assert b and all(np.any(v != 0) for v in b)
    results.append(dict(adapter=str(path.relative_to(root)), tensors=len(weights),
        parameters=sum(v.size for v in weights.values()),
        lora_b_l2=float(np.sqrt(sum(float(np.square(v, dtype=np.float64).sum()) for v in b))),
        sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
assert len(results) == 24
assert len({r["sha256"] for r in results}) == 24, "Duplicate adapter weights"
Path("reports/analysis/adapter_audit.json").write_text(json.dumps(results, indent=2) + "\n")
print("All 24 adapters are distinct, finite, and contain nonzero text-only LoRA updates.")
