#!/usr/bin/env python3
"""Build the concise, self-contained report and GPU replication notebook."""
import ast
import base64
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import zlib

OUTPUT=Path('CS577_Ke_Team_Update.ipynb')
MODULES=['gpu_diagnostics','evaluate_locked','notebook_functions','training_interventions',
         'training_phases','analyze_saved_runs','notebook_replication']


def bundle():
    sources={f'scripts/{name}.py':Path(f'scripts/{name}.py').read_text() for name in MODULES}
    sources['requirements-gpu.txt']=Path('requirements-gpu.txt').read_text()
    paths=list(Path('midi_manifests').glob('*.jsonl'))+[Path('midi_manifests/gemma3/model_revision.txt')]
    paths+=list(Path('reports/gpu/additive/manifests_aligned').glob('*.jsonl'))
    paths+=list(Path('reports/gpu/staged/manifests').glob('*.jsonl'))
    for group,names in {'interventions':['factorial_tasks','paired_tasks','longer_tasks','protocol','paired_protocol','longer_protocol'],
                        'additive':['tasks','anchor_tasks','protocol','anchor_protocol'],
                        'staged':['tasks','protocol']}.items():
        paths += [Path(f'reports/gpu/{group}/{name}.json') for name in names]
    inputs={str(p):p.read_text() for p in paths}
    # Preserve the exact prompt/scoring function ASTs, including inference-mode decorators.
    original=json.loads(Path('CS_577.ipynb').read_text())
    wanted={'example_prompt','encode_prompt','encode_labels','completion_logits','classify_rows'}
    functions=[]
    for cell in original['cells']:
        if cell['cell_type']!='code':continue
        src=''.join(cell['source']);lines=src.splitlines(keepends=True)
        for node in ast.parse(src).body:
            if isinstance(node,ast.FunctionDef) and node.name in wanted:
                start=min([node.lineno]+[d.lineno for d in node.decorator_list])-1
                functions.append(''.join(lines[start:node.end_lineno]))
    assert len(functions)==5
    inputs['CS_577.ipynb']=json.dumps(dict(nbformat=4,nbformat_minor=5,metadata={},cells=[
        dict(cell_type='code',id='exact-scoring-functions',metadata={},execution_count=None,outputs=[],
             source='\n\n'.join(functions).splitlines(keepends=True))]),ensure_ascii=False,indent=2)+'\n'
    templates=[]
    for t in json.loads(Path('reports/gpu/interventions/test_tasks.json').read_text()):
        cfg=json.loads(Path(t['training_config']).read_text())
        templates.append({k:cfg[k] for k in ('seed','condition','batching','objective')})
    inputs['replication/test_recipes.json']=json.dumps(templates,indent=2)+'\n'
    raw=json.dumps(inputs,ensure_ascii=False,sort_keys=True).encode()
    return sources,base64.b64encode(zlib.compress(raw,9)).decode(),hashlib.sha256(raw).hexdigest(),inputs


def literal(text):
    for delimiter in ("'''",'"""'):
        if delimiter not in text:return 'r'+delimiter+text+delimiter
    return repr(text)


def main():
    sources,packed,fingerprint,inputs=bundle()
    tables={};hashes={}
    for prefix,root,names in [('',Path('reports/gpu/interventions'),['test_summary','test_comparisons','test_error_review_with_definitions']),
        ('additive_',Path('reports/gpu/additive'),['summary','comparisons','dev_error_review','checkpoints']),
        ('staged_',Path('reports/gpu/staged'),['summary','comparisons','dev_error_review','checkpoints'])]:
        for name in names:
            p=root/f'{name}.csv'
            with p.open() as f:tables[prefix+name]=list(csv.DictReader(f))
            hashes[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
    for root in (Path('reports/gpu/additive'),Path('reports/gpu/staged')):
        audit=json.loads((root/'audit.json').read_text())
        for name,expected in audit['protocol_hashes'].items():assert hashlib.sha256((root/name).read_bytes()).hexdigest()==expected
    figures={name:base64.b64encode(Path(path).read_bytes()).decode() for name,path in {
        'test':'reports/gpu/interventions/locked_test_comparison.png',
        'additive':'reports/gpu/additive/additive_comparison.png',
        'staged':'reports/gpu/staged/staged_comparison.png'}.items()}
    metadata=dict(generated=datetime.now().astimezone().isoformat(timespec='seconds'),
        source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),csv_sha256=hashes,
        inputs_sha256=fingerprint,module_sha256={n:hashlib.sha256(s.encode()).hexdigest() for n,s in sources.items()})
    cells=[]
    def md(id,s):cells.append(dict(cell_type='markdown',id=id,metadata={},source=s.splitlines(keepends=True)))
    def code(id,s,hidden=False,outputs=None):
        cells.append(dict(cell_type='code',id=id,metadata={'jupyter':{'source_hidden':True}} if hidden else {},
            source=s.splitlines(keepends=True),execution_count=None,outputs=outputs or []))
    md('overview','''# CS577 — results & replication

**One file:** verified results, error-review tables, full training/evaluation code, frozen splits and configurations. No repository checkout or separate scripts needed. Expand the implementation cells to inspect/edit the code. Model weights download separately using an approved Gemma account.

| Completed comparison | Multilingual | Target-only |
|---|---:|---:|
| Candidate CE, A30 **test** | 75.4% | 80.7% |
| Additive three-auxiliary training, A40 **dev** | 38.6% | 66.7% |
| Separated pretraining, A40 **dev** | 61.4% | 56.1% |
| Sundanese-only auxiliary, A40 **dev** | 70.2% | 66.7% |

Paired accuracy requires both readings correct. Means use seeds 17/29/43; each split has 19 idioms. Staging improves multilingual **38.6 → 61.4%**, but its +5.3-point gain over identically staged target-only varies by seed (+21.1/−5.3/0.0) and remains below the stronger 66.7% target-only control. Sundanese's +3.5-point lead is also inconsistent. Both staged methods reach 68.4% at epoch 5; epoch 6 remains the declared endpoint. These are exploratory results, not a reliable baseline win.
''')
    code('embedded-results',"import base64, csv, html, json\nfrom pathlib import Path\nfrom IPython.display import HTML, Image, display\n"
        +f"TABLES=json.loads({json.dumps(tables,ensure_ascii=False)!r})\nFIGURES={figures!r}\nMETADATA={metadata!r}\n"
        +'''def show(rows):
    if not rows: return
    keys=list(rows[0]); esc=lambda x: html.escape(str(x))
    display(HTML('<table><tr>'+''.join('<th>'+esc(k)+'</th>' for k in keys)+'</tr>'+''.join('<tr>'+''.join('<td>'+esc(r.get(k,''))+'</td>' for k in keys)+'</tr>' for r in rows)+'</table>'))
def export_table(name, path):
    with Path(path).open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(TABLES[name][0])); writer.writeheader(); writer.writerows(TABLES[name])
# Independently recompute all 21 new endpoints from embedded predictions.
for study,endpoint in [('additive',3),('staged',6)]:
    for result in TABLES[study+'_summary']:
        if int(result['epoch'])!=endpoint: continue
        accuracies=[]
        for seed in (17,29,43):
            pairs={}
            for row in TABLES[study+'_dev_error_review']:
                pair=pairs.setdefault(row['idiom_key'],{})
                assert row['label'] not in pair
                pair[row['label']]=row[f"{result['condition']}_seed_{seed}"]==row['label']
            assert len(pairs)==19 and all(set(p)=={'literal','figurative'} for p in pairs.values())
            accuracy=sum(all(p.values()) for p in pairs.values())/19
            assert abs(accuracy-float(result[f'seed_{seed}']))<1e-12
            accuracies.append(accuracy)
        assert abs(sum(accuracies)/3-float(result['paired_accuracy']))<1e-12
print('Verified all 21 embedded A40 endpoints.')
''',hidden=True)
    code('results',"display(Image(data=base64.b64decode(FIGURES['staged'])))\n# Also available: FIGURES['additive'], FIGURES['test']; all tables are in TABLES.\n",outputs=[dict(output_type='display_data',metadata={},data={'image/png':figures['staged'],'text/plain':'Completed staged development comparison'})])
    md('replication-guide','''## Replicate on an allocated GPU / Colab

Choose a fresh project `WORKDIR`, then run the cells below. Set the setup/training switches to `True` when needed. All caches and weights stay under `CACHE_ROOT`; adapters and predictions stay under `WORKDIR`. The notebook contains no Slurm scripts and submits no jobs.

`SUITE`: **staged** (6 runs), **additive** (15, both target controls included), **factorial** (24 loss/batch controls), **paired** (6), **longer** (6), or **all** (57 primary runs). Historical A30 MIG checks are excluded from the primary replication. The optional test cell reproduces the fixed 15 comparisons after factorial training; additive/staged are dev-only.

Historical factorial/paired/longer/test used full **A30**; additive/staged used full **A40**, Python 3.12 and pinned packages. Use the recorded GPU for numerical replication; another Colab GPU may give different scores. Keep every condition in a suite on the same hardware. Run GPU training only in an allocated runtime, never on the Scholar front node.
''')
    code('settings',"import sys\nWORKDIR=Path.cwd()/'replications'/'run01'\nCACHE_ROOT=Path.cwd()/'.cache'\nPYTHON=sys.executable  # Or the absolute path to your prepared Python 3.12 environment.\nSUITE='staged'\nINSTALL=False\nDOWNLOAD_MODEL=False\nRUN_TRAINING=False\nRUN_TEST=False\n")
    code('replication-sources',"# Complete readable implementation; expand this cell to inspect the training loop.\nSOURCES={}\n"+
        ''.join(f"SOURCES[{name!r}]={literal(source)}\n" for name,source in sources.items()),hidden=True)
    code('frozen-inputs',f"# Exact training/dev/test manifests, task lists, model revision and scoring functions.\nPACKED_INPUTS={packed!r}\nINPUT_SHA256={fingerprint!r}\n",hidden=True)
    code('prepare',"from types import SimpleNamespace\nnamespace={'__name__':'notebook_replication'}\nexec(compile(SOURCES['scripts/notebook_replication.py'],'notebook_replication','exec'),namespace)\nreplica=SimpleNamespace(**namespace)\nWORKDIR=replica.prepare(WORKDIR,SOURCES,PACKED_INPUTS,INPUT_SHA256,CACHE_ROOT)\nprint('Workspace:',WORKDIR)\nprint('Suite:',SUITE,'—',len(replica.tasks_for(WORKDIR,SUITE)),'runs')\n")
    code('setup',"# Install into PYTHON; use a matching kernel if you also want to import these libraries here.\nif INSTALL: replica.install(WORKDIR,PYTHON)\nif DOWNLOAD_MODEL: replica.download_model(WORKDIR,PYTHON)\n")
    code('train',"# Sequential runs on the runtime's single GPU; completed matching runs are verified and skipped.\n# SFT / candidate CE, random / balanced / paired batching, data curricula, LR stages and AdamW resets are included.\nif RUN_TRAINING:\n    replica.train(WORKDIR,SUITE,PYTHON)\n    show(replica.summarize(WORKDIR,SUITE,PYTHON))\n# To audit previously completed runs: show(replica.summarize(WORKDIR,SUITE,PYTHON))\n")
    code('test',"# Fixed reported A30 recipes; no recipe selection from test outcomes.\n# First finish SUITE='factorial' on the same GPU. This checks dev reload before test evaluation.\nif RUN_TEST:\n    replica.evaluate_test(WORKDIR,PYTHON)\n    with (WORKDIR/'replication_test_results.csv').open() as f: show(list(csv.DictReader(f)))\n")
    md('handoff','''## Team handoff

**Alexander:** use the replication cells; frozen settings are embedded. Candidate CE uses mean-token candidate scores and `-s(gold) + logsumexp(s(literal), s(figurative))`. Common settings: batch 8, LoRA rank 8/alpha 16/dropout .05, AdamW weight decay .01, clip 1. Staged training uses 3 warmup epochs at 2e-4 then 3 full-target epochs at 1e-4 with fresh AdamW. Exact prior adapter paths: `TABLES['staged_checkpoints']` and `TABLES['additive_checkpoints']`.

**Jason:** `export_table('test_error_review_with_definitions','jason_review.csv')` exports all 38 test contexts, source glosses, and per-seed predictions. `staged_dev_error_review` and `additive_dev_error_review` are also embedded. Annotate a copy; source glosses are not independent sentence-label judgments.

[Full debugging report](https://github.com/Twinkle011230/CS577Final/blob/ke/debugging-error-analysis/reports/debugging_report.md). Source sentences/definitions: [MIDI / MultIdiom, Almheiri et al.](https://huggingface.co/datasets/Almheiri/MultIdiom), [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/); embedded dataset excerpts retain that license. Source/data hashes and generation commit are in `METADATA`. Code and analysis were prepared with Codex assistance; the team should review interpretations before submission.
''')
    nb=dict(nbformat=4,nbformat_minor=5,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python'},'colab':{'name':OUTPUT.name,'provenance':[]}},cells=cells)
    OUTPUT.write_text(json.dumps(nb,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(cells=len(cells),embedded_modules=len(sources),embedded_inputs=len(inputs),bytes=OUTPUT.stat().st_size)))


if __name__=='__main__':main()
