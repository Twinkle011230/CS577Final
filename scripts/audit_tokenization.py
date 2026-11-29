#!/usr/bin/env python3
"""Audit label boundaries and prompt budgets using the pinned tokenizer only."""
import json
from pathlib import Path
from transformers import AutoTokenizer
from analyze_saved_runs import read_jsonl, write_csv
from notebook_functions import load_functions

revision = Path("midi_manifests/gemma3/model_revision.txt").read_text().strip()
tokenizer = AutoTokenizer.from_pretrained("google/gemma-3-4b-it", revision=revision, local_files_only=True)
ns = load_functions("CS_577.ipynb", ["example_prompt", "encode_prompt", "encode_labels"],
                    {"LABELS": ("literal", "figurative"), "MAX_PROMPT_TOKENS": 512})
ids = ns["encode_labels"](tokenizer)
tokenization = dict(model="google/gemma-3-4b-it", revision=revision, ids=ids,
                    tokens={k: tokenizer.convert_ids_to_tokens(v) for k, v in ids.items()},
                    lengths={k: len(v) for k, v in ids.items()})
Path("reports/analysis/tokenization.json").write_text(json.dumps(tokenization, indent=2) + "\n")
results = []
for path in sorted(Path("midi_manifests").glob("*.jsonl")):
    rows = read_jsonl(path)
    modes = ["sentence"] if path.stem.endswith(tuple(["only", "repetition", "one", "multilingual"])) else ["sentence", "dialogue", "idiom_only"]
    for mode in modes:
        lengths = []
        by_language = {}
        for row in rows:
            prompt = ns["example_prompt"](row, mode)
            prefix = ns["encode_prompt"](tokenizer, row, mode)
            rendered = tokenizer.apply_chat_template([{"role": "user", "content": prompt}],
                                                      tokenize=False, add_generation_prompt=True)
            # Check both candidate labels, not just the gold answer.
            for label, label_ids in ids.items():
                joined = tokenizer.encode(rendered + label, add_special_tokens=False)
                assert joined == prefix + label_ids, (path, row["idiom_key"], label)
            lengths.append(len(prefix))
            by_language[row["language"]] = by_language.get(row["language"], 0) + len(prefix)
        results.append(dict(manifest=path.name, mode=mode, rows=len(rows), total_prompt_tokens=sum(lengths),
                            mean_prompt_tokens=sum(lengths)/len(lengths), max_prompt_tokens=max(lengths),
                            **by_language))
write_csv("reports/analysis/prompt_token_budgets.csv", results)
print(f"Verified both label boundaries on {sum(r['rows'] for r in results)} prompts; labels: {ids}")
