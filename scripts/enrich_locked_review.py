#!/usr/bin/env python3
"""Attach pinned source definitions to the locked-test human-review queue."""
import csv
import hashlib
import json
from pathlib import Path
import pandas as pd
from analyze_saved_runs import normalize,write_csv

ROOT=Path("reports/gpu/interventions")


def main():
    records,hashes={},{}
    for label in ("literal","figurative"):
        path=Path(".cache/source_dataset")/f"Javanese_{label}.parquet"
        hashes[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
        for r in pd.read_parquet(path).to_dict("records"):
            if isinstance(r["idiom"],str) and isinstance(r["sentence"],str):
                assert r["type"]==label
                records[normalize(r["idiom"]),label,normalize(r["sentence"])]=r
    with (ROOT/"test_error_review.csv").open() as f:rows=list(csv.DictReader(f))
    for row in rows:
        assert row["language"]=="Javanese"
        source=records[row["idiom_key"],row["label"],normalize(row["sentence"])]
        assert source["sentence"]==row["sentence"]
        row["source_idiom_definition"]=source["idiom_definition"]
        row["source_definition_non_english"]=source.get("idiom_definition_non_english","")
    write_csv(ROOT/"test_error_review_with_definitions.csv",rows)
    config=json.loads(Path("midi_manifests/experiment_config.json").read_text())
    (ROOT/"review_source_audit.json").write_text(json.dumps(dict(dataset=config["dataset"],revision=config["revision"],
        source_sha256=hashes,matched_rows=len(rows),definition_is_not_a_sentence_label_judgment=True),indent=2)+"\n")
    print(f"Matched {len(rows)} review rows to pinned source contexts and definitions.")


if __name__=="__main__":main()
