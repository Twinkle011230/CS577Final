#!/usr/bin/env python3
"""Verify manifests against pinned MIDI parquet files; enrich human review examples."""
import argparse
from collections import Counter
import json
from pathlib import Path
from urllib.request import urlopen

import pandas as pd
from analyze_saved_runs import normalize, read_jsonl, write_csv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("midi_manifests"))
    parser.add_argument("--output", type=Path, default=Path("reports/analysis"))
    args = parser.parse_args()
    config = json.loads((args.data / "experiment_config.json").read_text())
    cache = Path(".cache/source_dataset")
    cache.mkdir(parents=True, exist_ok=True)
    records, summary = {}, []
    for language in ("Arabic_UAE", "Javanese", "Arabic_Syrian", "Sundanese", "Japanese"):
        for label in ("literal", "figurative"):
            path = cache / f"{language}_{label}.parquet"
            if not path.exists():
                url = (f'https://huggingface.co/datasets/{config["dataset"]}/resolve/{config["revision"]}'
                       f'/{language}/{label}-00000-of-00001.parquet')
                with urlopen(url, timeout=45) as response:
                    path.write_bytes(response.read())
            rows = pd.read_parquet(path).to_dict("records")
            counts = Counter(r["type"] for r in rows)
            assert set(counts) == {label}, (language, label, counts)
            summary.append(dict(language=language, file_label=label, rows=len(rows), type_column_counts=dict(counts)))
            for r in rows:
                if isinstance(r["idiom"], str) and isinstance(r["sentence"], str):
                    records[language, normalize(r["idiom"]), label, normalize(r["sentence"])] = r
    checked = 0
    for path in args.data.glob("*.jsonl"):
        for row in read_jsonl(path):
            k = row["language"], row["idiom_key"], row["label"], row["sentence_key"]
            source = records[k]
            assert source["sentence"] == row["sentence"]
            assert source["dialogue"] == row["dialogue"]
            checked += 1
    import csv
    with (args.output / "manual_review_queue.csv").open() as f:
        queue = list(csv.DictReader(f))
    for row in queue:
        source = records[row["target"], row["idiom_key"], row["label"], normalize(row["sentence"])]
        row["source_idiom_definition"] = source["idiom_definition"]
        row["source_definition_non_english"] = source.get("idiom_definition_non_english", "")
    write_csv(args.output / "manual_review_with_definitions.csv", queue)
    audit = dict(dataset=config["dataset"], revision=config["revision"], source_files=summary,
                 manifest_rows_verified=checked)
    (args.output / "source_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(f"Verified {checked} manifest row occurrences against all 10 source files.")


if __name__ == "__main__":
    main()
