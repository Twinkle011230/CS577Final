#!/usr/bin/env python3
"""Build a self-contained teammate notebook with embedded, verified result tables."""
import base64
import csv
from datetime import datetime
import hashlib
import html
import json
from pathlib import Path
import subprocess

ROOT=Path("reports/gpu/interventions")
ADDITIVE=Path("reports/gpu/additive")
STAGED=Path("reports/gpu/staged")
OUTPUT=Path("CS577_Ke_Team_Update.ipynb")
GITHUB="https://github.com/Twinkle011230/CS577Final/blob/ke/debugging-error-analysis/"


def table_html(rows,columns=None,limit=None):
    if not rows:return "<p>No rows.</p>"
    columns=columns or list(rows[0])
    esc=lambda x:html.escape(str(x))
    head="<tr>"+"".join(f"<th>{esc(c)}</th>" for c in columns)+"</tr>"
    body="".join("<tr>"+"".join(f"<td>{esc(row.get(c,''))}</td>" for c in columns)+"</tr>" for row in rows[:limit])
    return '<div style="overflow-x:auto"><table>'+head+body+"</table></div>"


def main():
    tables,hashes={},{}
    def embed(name,path):
        with path.open(newline="") as f:tables[name]=list(csv.DictReader(f))
        hashes[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
    for name in ("test_summary","test_comparisons","test_error_review_with_definitions","test_pattern_summary"):
        embed(name,ROOT/f"{name}.csv")
    complete=(ADDITIVE/"audit.json").exists()
    if complete:
        audit=json.loads((ADDITIVE/"audit.json").read_text())
        for name,expected in audit["protocol_hashes"].items():
            assert hashlib.sha256((ADDITIVE/name).read_bytes()).hexdigest()==expected, "Stale additive audit"
        for name in ("summary","comparisons","dev_error_review","pair_patterns","batch_audit","checkpoints"):
            embed("additive_"+name,ADDITIVE/f"{name}.csv")
    figures={"locked_test_comparison":base64.b64encode((ROOT/"locked_test_comparison.png").read_bytes()).decode()}
    staged_complete=(STAGED/"audit.json").exists()
    if staged_complete:
        staged_audit=json.loads((STAGED/"audit.json").read_text())
        for name,expected in staged_audit["protocol_hashes"].items():
            assert hashlib.sha256((STAGED/name).read_bytes()).hexdigest()==expected, "Stale staged audit"
        for name in ("summary","comparisons","dev_error_review","batch_audit","checkpoints"):
            embed("staged_"+name,STAGED/f"{name}.csv")
        figures["staged_comparison"]=base64.b64encode((STAGED/"staged_comparison.png").read_bytes()).decode()
    if complete and (ADDITIVE/"additive_comparison.png").exists():
        figures["additive_comparison"]=base64.b64encode((ADDITIVE/"additive_comparison.png").read_bytes()).decode()
    all_tasks=[]
    for name in ("tasks","anchor_tasks"):
        all_tasks.extend(json.loads((ADDITIVE/f"{name}.json").read_text()))
    completed=0
    for t in all_tasks:
        paths=list(Path(t["output"]).rglob("epochs.json"))
        if len(paths)==1 and len(json.loads(paths[0].read_text()))==t["epochs"]:completed+=1
    if complete:completed=len(all_tasks)
    new_result_note="The new study has no verified aggregate result yet."
    if complete:
        end={r["condition"]:100*float(r["paired_accuracy"]) for r in tables["additive_summary"] if int(r["epoch"])==3}
        new_result_note=(f"**New full-A40 dev means:** multilingual {end['additive_multilingual']:.1f}%, "
            f"target-finish {end['multilingual_target_finish']:.1f}%, Sundanese auxiliary {end['additive_related']:.1f}%; "
            f"matched-compute target-only {end['target_repeat150']:.1f}% and original-budget target-only {end['target_only']:.1f}%. "
            "These are exploratory development results, not new test scores.")
    if staged_complete:
        end={r["condition"]:100*float(r["paired_accuracy"]) for r in tables["staged_summary"] if int(r["epoch"])==6}
        new_result_note+=(f"\n\n**Final staged follow-up: all 6/6 runs completed and audited.** "
            f"Multilingual {end['target_plus_multilingual']:.1f}% versus matched staged target-only "
            f"{end['target_only']:.1f}% dev paired accuracy. This numerical gain is inconsistent across seeds "
            "and remains below the earlier 66.7% target-only control. All 21 new full-A40 runs are complete; no jobs remain for these studies.")
    timestamp=datetime.now().astimezone().isoformat(timespec="seconds")
    commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    metadata=dict(snapshot_time=timestamp,source_commit=commit,csv_sha256=hashes,
                  completed_additive_runs=completed,planned_additive_runs=len(all_tasks),
                  additive_results_verified=complete)
    metadata["staged_results_verified"]=staged_complete
    cells=[]
    def md(id,text):
        cells.append(dict(cell_type="markdown",id=id,metadata={},source=text.splitlines(keepends=True)))
    def code(id,text,outputs=None):
        cells.append(dict(cell_type="code",id=id,metadata={},execution_count=None,
                          source=text.splitlines(keepends=True),outputs=outputs or []))
    def display_cell(id,name,columns=None,limit=None):
        source=f"show_table({name!r}, columns={columns!r}, limit={limit!r})\n"
        output=dict(output_type="display_data",metadata={},data={"text/html":table_html(tables[name],columns,limit),
                                                               "text/plain":f"Embedded {name}: {len(tables[name])} rows"})
        code(id,source,[output])
    md("overview",f"""# CS577 — Ke's experiment and debugging handoff

For Alexander, Jason, Ke, and Dinmukhamed. Snapshot: **{timestamp}**.

**This single notebook is self-contained:** verified tables, per-example errors, and figures are embedded. Open it in Colab/Jupyter and read the saved outputs, or run its CPU-only cells. No dataset folder, adapter, GPU, Hugging Face token, or package installation is needed to read/recompute the embedded tables. It does not retrain models.

**Completed finding:** changing the training objective improved Javanese multilingual sentence paired accuracy from **64.9% to 75.4%**, but matched candidate-CE target-only reached **80.7%**. We have not established positive multilingual transfer. The archived target-only baseline was also **75.4%**.

**New follow-up:** {completed}/{len(all_tasks)} additive/curriculum training runs completed at this snapshot; {"all results verified below" if complete else "experiments are still running and are not final results"}. These use **dev only**, with full-A40 controls. Earlier locked test results below are from full A30; do not pool the two hardware settings.

{new_result_note}

[Full report]({GITHUB}reports/debugging_report.md) · [Original training notebook]({GITHUB}CS_577.ipynb) · [Branch]({GITHUB.removesuffix('blob/ke/debugging-error-analysis/')}tree/ke/debugging-error-analysis)
""")
    md("ready-to-sync","""## Message you can send to the team

> I audited the notebook, saved predictions, metrics, data splits, and adapters, and completed controlled loss/batching/duration experiments. Candidate CE improved multilingual test paired accuracy by 10.5 points against a fresh same-environment control (64.9 → 75.4%), mainly by recovering figurative readings. However, target-only with the same CE recipe scored 80.7%, so this is an optimization improvement, not demonstrated multilingual superiority. The new follow-up retains all 50 target idioms and tests additive auxiliary data and a target-only finishing epoch against both compute-matched and original-budget target-only controls. See the current completion status and any verified results in this notebook.
""")
    if staged_complete:
        cells[-1]["source"]=("## Message you can send to the team\n\n"
            "> All experiments and audits are complete. Candidate CE improved multilingual test paired accuracy "
            "from 64.9% to 75.4%, but same-loss target-only reached 80.7%. The additional 21 full-A40 dev runs "
            "show that keeping all target idioms alone does not fix the three-language mixture (38.6% vs 66.7% "
            "matched target-only). Separated auxiliary pretraining improves it to 61.4%, beating its identically "
            "staged target-only control at 56.1%, but not the stronger earlier target-only control. Sundanese-only "
            "auxiliary training reaches 70.2% vs 66.7%; both positive differences vary across seeds and are exploratory. "
            "The notebook embeds all results, error-review tables, figures, and checkpoint paths.\n").splitlines(keepends=True)
    payload=json.dumps(tables,ensure_ascii=False)
    code("embedded-data","import base64, csv, html, io, json\nfrom pathlib import Path\nfrom IPython.display import HTML, Image, display\n\n"
        +f"TABLES = json.loads({payload!r})\nMETADATA = json.loads({json.dumps(metadata)!r})\n\n"
        +f"FIGURES = {figures!r}\n\n"
        +"def show_table(name, columns=None, limit=None):\n"
        +"    rows = TABLES[name]\n    columns = columns or list(rows[0])\n"
        +"    esc = lambda x: html.escape(str(x))\n"
        +"    head = '<tr>' + ''.join('<th>' + esc(c) + '</th>' for c in columns) + '</tr>'\n"
        +"    body = ''.join('<tr>' + ''.join('<td>' + esc(r.get(c, '')) + '</td>' for c in columns) + '</tr>' for r in rows[:limit])\n"
        +"    display(HTML('<div style=\"overflow-x:auto\"><table>' + head + body + '</table></div>'))\n\n"
        +"def export_table(name, destination):\n"
        +"    # Call explicitly to save a copy for annotations; original embedded rows stay unchanged.\n"
        +"    with Path(destination).open('w', newline='', encoding='utf-8') as f:\n"
        +"        writer = csv.DictWriter(f, fieldnames=list(TABLES[name][0]))\n"
        +"        writer.writeheader(); writer.writerows(TABLES[name])\n\n"
        +"print('Snapshot:', METADATA['snapshot_time'])\nprint('Embedded tables:', ', '.join(TABLES))\n")
    md("completed-results","""## Completed controlled results: Javanese sentences

Paired accuracy requires **both literal and figurative readings of an idiom to be correct**. Means use seeds 17, 29, and 43. There are only 19 dev and 19 test idioms.

| Fresh full-A30 recipe | Dev paired | Test paired |
|---|---:|---:|
| Original random SFT, target-only | 50.9% | 73.7% |
| Original random SFT, multilingual | 50.9% | 64.9% |
| Candidate CE, multilingual | 61.4% | **75.4%** |
| Candidate CE, target-only (matched recipe) | 64.9% | **80.7%** |
| Balanced-batch SFT, target-only (dev-selected) | 71.9% | **82.5%** |

The historical Colab archive was 75.4% target-only / 61.4% multilingual. The controlled improvement estimate is **+10.5 pp**, using the fresh 64.9% multilingual control, not a cross-environment comparison with the archive. The selected multilingual result exceeds fresh original target-only by only +1.8 pp, with descriptive 95% interval [−14.0, +15.8]; it trails matched CE target-only by −5.3 pp [−17.5, +5.3]. Do not report a reliable baseline win.

The table below embeds exact fractions and every seed for both splits. **Values are fractions, not percentages.**
""")
    display_cell("completed-exact-table","test_summary")
    display_cell("completed-comparisons","test_comparisons")
    png=ROOT/"locked_test_comparison.png"
    code("completed-figure","display(Image(data=base64.b64decode(FIGURES['locked_test_comparison'])))\n",[
        dict(output_type="display_data",metadata={},data={"image/png":base64.b64encode(png.read_bytes()).decode(),
                                                         "text/plain":"Locked development and exploratory test comparison"})])
    md("diagnosis","""## What was checked, and what improved

- Saved metrics match recomputed predictions; no label swap, exact split leakage, prompt truncation, or reused identical adapter explains the decline. A completion-marker guard now prevents silently reusing runs after hyperparameters change.
- All 15 locked adapter evaluations reproduced dev scores exactly after reload. The completed intervention study checked 165 metric files and 6,270 saved prediction records.
- Candidate CE directly optimizes the same literal-vs-figurative score comparison used at evaluation. Multilingual test figurative recall improved **77.2 → 87.7%**, while literal recall changed **87.7 → 85.9%**. Seven idiom–seed pairs changed from all-literal to both correct, one correct pair became all-figurative: net six additional correct pairs.
- Globally balanced SFT batches helped target-only more than multilingual. Keeping complete idiom pairs in a batch did not help. With random CE, extending training from 3 to 6 epochs lowered multilingual dev **61.4 → 49.1%** despite lower training loss. Earlier mixture-weight changes also failed to yield a stable win.
- The original fixed-100-row multilingual design replaces half the target idioms: **25 target pairs + 25 auxiliary pairs**, versus **50 target pairs** for target-only. Reduced coverage/exposure and auxiliary interference remain confounded. The new study tests retaining the full target set.

These are exploratory results on small, repeatedly inspected splits. The original test set was already examined before debugging; the locked comparison is not a new blind confirmation. Effects established for Javanese sentences should not be generalized to UAE Arabic or dialogue without testing.
""")
    md("alexander","""## Alexander: current recipe and training handoff

For the improved multilingual recipe: **candidate CE, random batches, LR 2e-4, 3 epochs, batch 8, LoRA rank 8 / alpha 16 / dropout 0.05**, AdamW weight decay 0.01, clip norm 1.0. Gemma-3-4b-it remains pinned to the original revision.

For each candidate label, score the mean token log probability, `s(label)`. Optimize `-s(gold) + logsumexp(s(literal), s(figurative))`. This uses two candidate training forwards per example, versus one for SFT; compare language conditions under the **same objective and budget**.

Keep the matched-CE target-only control and the dev-selected balanced-SFT target-only baseline in the report. Exact checkpoint paths are in the linked repository protocols; large model weights, caches and credentials stay local in the Scholar project directory. Use Slurm for GPU work.
""")
    md("jason","""## Jason: embedded error-analysis queue

The complete **38-row** test review queue is embedded below, including source sentences, source idiom definitions, and per-seed predictions for all relevant controls. `*_correct` counts correct predictions out of three seeds. The source gloss describes the idiom, not an independent annotation of whether this particular sentence is literal or figurative.

Examples: `nututi layangan pedhot` improves from 0/3 to 2/3 paired successes; `mangan ati` from 2/3 to 3/3; `alon-alon waton kelakon` declines from 2/3 to 1/3. Review ambiguity/context cues and whether the error is a reading bias, missing idiom knowledge, or another issue. Avoid relabeling examples just because a model disagrees.

To annotate a CSV copy, run `export_table('test_error_review_with_definitions', 'jason_review.csv')`. This export is optional and does not alter the notebook's embedded evidence.
""")
    display_cell("error-review","test_error_review_with_definitions",[
        "idiom_key","label","sentence","source_idiom_definition","multilingual_correct",
        "matched_target_correct","dev_tuned_target_correct","review_category","reviewer_notes"])
    md("new-design",f"""## New additive / curriculum study — {"completed" if complete else "in progress"}

**{completed}/{len(all_tasks)} runs completed at snapshot time.** All use full A40, candidate CE, random batches, LR 2e-4, three epochs, and the same three seeds. The primary endpoint is **epoch-3 dev**, not test.

| Condition | Rows per epoch | Target idioms retained | Updates | Target row presentations |
|---|---:|---:|---:|---:|
| Target-only original-budget reference | 100 | 50 | 39 | 300 |
| Target-only repetition control | 150 | 50 | 57 | 450 |
| Full target + original multilingual auxiliaries | 150 | 50 | 57 | 300 |
| Full target + Sundanese | 150 | 50 | 57 | 300 |
| Multilingual epochs 1/2, target-only epoch 3 | 150 | 50 | 57 | 350 |

The four 150-row conditions have identical label positions and shuffled batch indices within seed, so per-update label counts match. The finishing condition preserves optimizer state and learning rate when it switches data. Both target-only controls are necessary: the 150-row control matches compute; the 100-row reference checks whether extra target repetition simply worsens that control.

The initial full-A30 submission was cancelled while pending due to resource availability. Two initial A40 runs were stopped before any dev checkpoint completed after a data-only audit detected a batch-label-order confound. Their corrected replacements use fresh directories and are the only main runs analyzed. See the repository job history for the complete record.

[Main protocol]({GITHUB}reports/gpu/additive/protocol.json) · [Reference protocol]({GITHUB}reports/gpu/additive/anchor_protocol.json) · [Job history]({GITHUB}reports/gpu/additive/job_history.json)
""")
    if complete:
        final=[r for r in tables["additive_summary"] if int(r["epoch"])==3]
        labels={"target_only":"Target-only, 100 rows","target_repeat150":"Target-only, 150 rows",
                "additive_multilingual":"Full target + multilingual","additive_related":"Full target + Sundanese",
                "multilingual_target_finish":"Multilingual → target finish"}
        lines=["## New study: fixed epoch-3 dev results\n",
               "These are **dev** scores, not new test results. All rows below use full A40 and candidate CE.\n",
               "| Condition | Seed 17 | Seed 29 | Seed 43 | Mean |",
               "|---|---:|---:|---:|---:|"]
        for r in final:
            values=[f"{100*float(r[k]):.1f}%" for k in ("seed_17","seed_29","seed_43","paired_accuracy")]
            lines.append("| "+" | ".join([labels[r["condition"]],*values])+" |")
        md("additive-final-readable","\n".join(lines)+"\n")
        code("verify-additive-pairs","""# Recompute every new endpoint from the embedded per-example predictions.
# No data folder, GPU, or previously saved metric implementation is required.
verified = 0
for result in TABLES['additive_summary']:
    if int(result['epoch']) != 3:
        continue
    condition = result['condition']
    per_seed = []
    for seed in (17, 29, 43):
        pairs = {}
        for row in TABLES['additive_dev_error_review']:
            pair = pairs.setdefault(row['idiom_key'], {})
            assert row['label'] not in pair
            pair[row['label']] = row[f'{condition}_seed_{seed}'] == row['label']
        assert len(pairs) == 19
        assert all(set(p) == {'literal', 'figurative'} for p in pairs.values())
        accuracy = sum(all(p.values()) for p in pairs.values()) / len(pairs)
        assert abs(accuracy - float(result[f'seed_{seed}'])) < 1e-12
        per_seed.append(accuracy)
        verified += 1
    assert abs(sum(per_seed) / 3 - float(result['paired_accuracy'])) < 1e-12
assert verified == 15
print('Verified all 15 new epoch-3 paired accuracies from embedded predictions.')
""")
        display_cell("additive-summary","additive_summary")
        display_cell("additive-comparisons","additive_comparisons")
        display_cell("additive-patterns","additive_pair_patterns")
        md("additive-checkpoints-note","Alexander: the following are the exact final adapter paths under the Scholar project directory. Weights are local, not embedded in this readout notebook.\n")
        display_cell("additive-checkpoints","additive_checkpoints")
        md("additive-limits","These tables are development results only. Accuracy and delta values are fractions. Epochs 1/2 are diagnostic; compare epoch 3 across all seeds. Intervals resample 19 idioms with seeds averaged within idiom; repeated dev use and multiple comparisons limit any claim of generalization. The Sundanese-only arm is a related-language diagnostic, not the same three-auxiliary multilingual method.\n")
        png=ADDITIVE/"additive_comparison.png"
        if png.exists():
            code("additive-figure","display(Image(data=base64.b64decode(FIGURES['additive_comparison'])))\n",[
                dict(output_type="display_data",metadata={},data={"image/png":base64.b64encode(png.read_bytes()).decode(),
                                                                 "text/plain":"Additive dev comparisons"})])
    else:
        md("pending-note","**No conclusion about the new methods yet.** The notebook will be regenerated with every condition and seed after all results are verified; partial seeds or early epochs are not used to declare success.\n")
    md("staged-design",f"""## Separated pretraining follow-up — {"completed and audited" if staged_complete else "pending final verification"}

Six fixed runs compare **three auxiliary-only warmup epochs, then three full target-language epochs**, against a target-only control with the same stages, LR schedule, and compute. Warmup uses 50 rows at LR 2e-4. The target stage uses the exact original 100 target rows at LR 1e-4, with a fresh AdamW optimizer at epoch 4. Each run uses 450 row presentations and 60 updates. Seeds: 17, 29, 43; full A40; candidate CE.

The fixed endpoint is **epoch-6 dev**. This follow-up was declared after inspecting the first two additive seeds. It is exploratory, with no new test evaluation. Relative to joint additive training, this package changes data order, target LR, and optimizer reset together; it does not isolate their individual effects. The language contrast within this study holds those choices fixed. The original 100-row and compute-matched 150-row target-only controls remain additional references.

[Frozen protocol]({GITHUB}reports/gpu/staged/protocol.json). This is the final planned follow-up; no earlier-epoch selection or threshold tuning is counted as an improvement.
""")
    if staged_complete:
        final=[r for r in tables["staged_summary"] if int(r["epoch"])==6]
        lines=["### Fixed epoch-6 dev results", "", "| Condition | Seed 17 | Seed 29 | Seed 43 | Mean |", "|---|---:|---:|---:|---:|"]
        for r in final:
            values=[f"{100*float(r[k]):.1f}%" for k in ("seed_17","seed_29","seed_43","paired_accuracy")]
            lines.append("| "+" | ".join([r["condition"],*values])+" |")
        md("staged-final-readable","\n".join(lines)+"\n")
        md("staged-interpretation","""### What this establishes

Multilingual exceeds the **same staged method** by **+5.3 percentage points**, with seed-wise differences **+21.1, −5.3, 0.0**. The descriptive idiom-bootstrap interval is **[−3.5, +14.0]**. This is a numerical mean gain, not a stable cross-seed win. It remains **5.3 points below** the prior 150-row target-only control (66.7%).

Against joint additive multilingual, the staged package improves **38.6 → 61.4%**, in all three seeds. Data order, optimizer reset, and target learning rate changed together, so this experiment does not attribute that recovery to one component. Actual AdamW step counters confirm the epoch-4 reset in every run.

Both staged methods have identical mean sentence balanced accuracy (**75.4%**). Multilingual trades some literal recall (93.0 → 86.0%) for figurative recall (57.9 → 64.9%), producing three more fully correct idiom–seed pairs (32 → 35 out of 57). This is a change in error distribution, not a universal accuracy improvement. At epoch 5, both methods average **68.4%** paired accuracy; the declared endpoint remains epoch 6. Selecting that earlier checkpoint would not demonstrate a same-method multilingual advantage.

All 21 new A40 runs are complete: **81 checkpoint metric files and 3,078 prediction records** verified. Results use repeatedly inspected dev data (19 idioms); there is no new test evaluation. Jason can export `staged_dev_error_review` for the complete 38-row dev review queue. No further adaptive runs are part of this study.
""")
        code("verify-staged-pairs","""verified = 0
for result in TABLES['staged_summary']:
    if int(result['epoch']) != 6:
        continue
    per_seed = []
    for seed in (17, 29, 43):
        pairs = {}
        for row in TABLES['staged_dev_error_review']:
            pair = pairs.setdefault(row['idiom_key'], {})
            assert row['label'] not in pair
            pair[row['label']] = row[f"{result['condition']}_seed_{seed}"] == row['label']
        assert len(pairs) == 19 and all(set(p) == {'literal', 'figurative'} for p in pairs.values())
        accuracy = sum(all(p.values()) for p in pairs.values()) / 19
        assert abs(accuracy - float(result[f'seed_{seed}'])) < 1e-12
        per_seed.append(accuracy)
        verified += 1
    assert abs(sum(per_seed) / 3 - float(result['paired_accuracy'])) < 1e-12
assert verified == 6
print('Verified all six staged epoch-6 endpoints from embedded predictions.')
""")
        display_cell("staged-summary","staged_summary")
        display_cell("staged-comparisons","staged_comparisons")
        display_cell("staged-checkpoints","staged_checkpoints")
        code("staged-figure","display(Image(data=base64.b64decode(FIGURES['staged_comparison'])))\n",[
            dict(output_type="display_data",metadata={},data={"image/png":figures["staged_comparison"],"text/plain":"Staged dev comparisons"})])
    md("sources",f"""## Provenance and files to sync

Share **`{OUTPUT.name}`** as the single readout file. It embeds the data needed to inspect the tables and export Jason's review queue. For training reproduction, use the GitHub branch and its scripts/protocols; this handoff notebook deliberately contains no training job submission or credentials.

Source branch commit at generation: `{commit}`. CSV hashes and generation timestamp are stored in `METADATA` in the embedded-data cell. The notebook can be regenerated from the repository with `python scripts/build_team_handoff.py`.

Embedded source sentences and idiom definitions come from [MIDI / MultIdiom by Almheiri et al.](https://huggingface.co/datasets/Almheiri/MultIdiom), licensed [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Those dataset excerpts and transformations retain that attribution and license. Code and analysis were prepared with Codex assistance; the team should review interpretations before submission.
""")
    notebook=dict(nbformat=4,nbformat_minor=5,metadata={"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},
        "language_info":{"name":"python"},"colab":{"name":OUTPUT.name,"provenance":[]}},cells=cells)
    OUTPUT.write_text(json.dumps(notebook,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps(dict(notebook=str(OUTPUT),cells=len(cells),bytes=OUTPUT.stat().st_size,
                         completed_additive_runs=completed,additive_results_verified=complete)))


if __name__=="__main__":main()
