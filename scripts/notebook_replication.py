"""Portable notebook workflow; training runs only on an allocated CUDA device."""
import base64
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys
import zlib

SUITES = {
    'factorial': ['reports/gpu/interventions/factorial_tasks.json'],
    'paired': ['reports/gpu/interventions/paired_tasks.json'],
    'longer': ['reports/gpu/interventions/longer_tasks.json'],
    'additive': ['reports/gpu/additive/tasks.json', 'reports/gpu/additive/anchor_tasks.json'],
    'staged': ['reports/gpu/staged/tasks.json'],
}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare(workdir, sources, packed_inputs, expected_hash, cache_root=None):
    """Unpack only embedded, hash-checked sources/data; never overwrite changed files."""
    root = Path(workdir).resolve()
    raw = zlib.decompress(base64.b64decode(packed_inputs))
    assert hashlib.sha256(raw).hexdigest() == expected_hash
    files = {**json.loads(raw), **sources}
    for name, text in files.items():
        path = root / name
        if Path(name).is_absolute() or '..' in Path(name).parts:
            raise ValueError('Unsafe embedded path')
        if path.exists() and path.read_bytes() != text.encode():
            raise FileExistsError(f'{path} differs; select a fresh WORKDIR')
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(text.encode())
    cache = Path(cache_root).resolve() if cache_root else root / '.cache'
    cache.mkdir(parents=True, exist_ok=True)
    env = {'HF_HOME': str(cache/'huggingface'), 'HF_HUB_CACHE': str(cache/'huggingface/hub'),
           'XDG_CACHE_HOME': str(cache), 'TORCH_HOME': str(cache/'torch'),
           'TRITON_CACHE_DIR': str(cache/'triton'), 'CUDA_CACHE_PATH': str(cache/'cuda'),
           'PIP_CACHE_DIR': str(cache/'pip'), 'CUBLAS_WORKSPACE_CONFIG': ':4096:8',
           'TOKENIZERS_PARALLELISM': 'false', 'OMP_NUM_THREADS': '4',
           'PYTORCH_ALLOC_CONF': 'expandable_segments:True'}
    os.environ.update(env)
    (root/'replication_environment.json').write_text(json.dumps(env, indent=2)+'\n')
    return root


def install(workdir, python=sys.executable):
    subprocess.run([str(python), '-m', 'pip', 'install', '-r', 'requirements-gpu.txt',
                    '--extra-index-url', 'https://download.pytorch.org/whl/cu130'], cwd=workdir, check=True)


def download_model(workdir, python=sys.executable):
    # Prompt in the notebook kernel, not a subprocess without Jupyter stdin support.
    env = os.environ.copy()
    if not env.get('HF_TOKEN') and not (Path(env['HF_HOME'])/'token').exists():
        from getpass import getpass
        env['HF_TOKEN'] = getpass('Hugging Face token (Gemma-approved account): ')
    program = '''import os
from pathlib import Path
from huggingface_hub import get_token, login, snapshot_download
if os.environ.get("HF_TOKEN"):
    login(token=os.environ["HF_TOKEN"], add_to_git_credential=False)
assert get_token(), "Configure Gemma access before downloading"
revision=Path("midi_manifests/gemma3/model_revision.txt").read_text().strip()
snapshot_download("google/gemma-3-4b-it", revision=revision, ignore_patterns=["*.msgpack", "*.h5"])
print("Pinned Gemma checkpoint cached in", os.environ["HF_HOME"])
'''
    subprocess.run([str(python), '-c', program], cwd=workdir, env=env, check=True)


def tasks_for(workdir, suite):
    names = list(SUITES) if suite == 'all' else [suite]
    tasks = []
    for name in names:
        for relative in SUITES[name]:
            for task in json.loads((Path(workdir)/relative).read_text()):
                tasks.append((name, task))
    return tasks


def training_args(task):
    args = ['train', '--notebook-gpu', '--deterministic', '--target', task['target'],
            '--seed', str(task['seed']), '--conditions', task['condition'], '--learning-rates', str(task['learning_rate']),
            '--epochs', str(task['epochs']), '--batching', task['batching'], '--objective', task['objective'],
            '--output', task['output']]
    if 'manifest_dir' in task:
        args += ['--manifest-dir', task['manifest_dir']]
    for key in ('epoch_manifests', 'epoch_learning_rates', 'reset_optimizer_epochs'):
        if key in task:
            args += ['--'+key.replace('_','-'), *map(str,task[key])]
    return args


def validate_run(root, task):
    from analyze_saved_runs import metrics, read_jsonl
    from training_interventions import make_batches
    paths = list((root/task['output']).rglob('epochs.json'))
    assert len(paths)==1, f"Incomplete or ambiguous run: {task['output']}"
    directory = paths[0].parent
    config = json.loads((directory/'config.json').read_text())
    for key in ('target','seed','condition','epochs','learning_rate','batching','objective'):
        assert config[key] == task[key], key
    expected_manifests = task.get('epoch_manifests', [str(Path(task.get('manifest_dir','midi_manifests'))/f"{task['target']}_{task['seed']}_{task['condition']}.jsonl")]*task['epochs'])
    assert [m['path'] for m in config['epoch_manifests']] == expected_manifests
    assert config['epoch_learning_rates'] == task.get('epoch_learning_rates',[task['learning_rate']]*task['epochs'])
    assert config['reset_optimizer_epochs'] == task.get('reset_optimizer_epochs',[])
    for key, relative in [('runner_sha256','scripts/gpu_diagnostics.py'),('notebook_sha256','CS_577.ipynb'),
                          ('batching_implementation_sha256','scripts/training_interventions.py'),('phase_implementation_sha256','scripts/training_phases.py')]:
        assert config['environment'][key] == digest(root/relative), key
    logs = json.loads(paths[0].read_text())
    assert [r['epoch'] for r in logs] == list(range(1,task['epochs']+1)), 'Run is not complete'
    dev_path = root/f"midi_manifests/{task['target']}_dev.jsonl"
    dev = read_jsonl(dev_path)
    assert config['dev_sha256'] == digest(dev_path)
    batches = json.loads((directory/'batches.json').read_text())
    rng = random.Random(task['seed'])
    steps = 0
    for log, manifest in zip(logs,config['epoch_manifests']):
        path = root/manifest['path']; rows = read_jsonl(path)
        assert manifest['sha256'] == digest(path) and manifest['rows'] == len(rows)
        actual = [b for b in batches if b['epoch'] == log['epoch']]
        assert [b['indices'] for b in actual] == make_batches(rows,rng,task['batching'])
        for b in actual:
            assert math.isfinite(b['loss'])
            for label in ('literal','figurative'):
                assert b[label] == sum(rows[i]['label']==label for i in b['indices'])
        reset = log['epoch'] in config['reset_optimizer_epochs']
        if reset: steps = 0
        assert log['optimizer_reset'] == reset and log['optimizer_steps_before'] == ([steps] if steps else [])
        steps += len(actual)
        assert log['optimizer_steps_after'] == [steps]
        assert log['lr'] == config['epoch_learning_rates'][log['epoch']-1]
        cp = directory/f"epoch_{log['epoch']}"
        pred = read_jsonl(cp/'dev_sentence_predictions.jsonl')
        assert [(r['idiom_key'],r['label']) for r in pred] == [(r['idiom_key'],r['label']) for r in dev]
        assert all(math.isfinite(v) for r in pred for v in r['label_scores'].values())
        assert all(r['prediction']==max(r['label_scores'],key=r['label_scores'].get) for r in pred)
        saved = json.loads((cp/'dev_sentence_metrics.json').read_text())
        assert all(math.isclose(v,saved[k],abs_tol=1e-12) and math.isclose(v,log[k],abs_tol=1e-12) for k,v in metrics(pred).items())
    assert (directory/f"epoch_{task['epochs']}/adapter/adapter_model.safetensors").is_file()
    return directory, logs, config


def train(workdir, suite='staged', python=sys.executable, indices=None):
    tasks = tasks_for(workdir, suite)
    for index in (range(len(tasks)) if indices is None else indices):
        subprocess.run([str(python), 'scripts/notebook_replication.py', 'train', suite, str(index)], cwd=workdir, check=True)


def summarize(workdir, suite='staged', python=sys.executable):
    subprocess.run([str(python), 'scripts/notebook_replication.py', 'summarize', suite], cwd=workdir, check=True)
    with (Path(workdir)/f'replication_{suite}_summary.csv').open() as f:
        return list(csv.DictReader(f))


def collect(root, suite):
    from analyze_saved_runs import write_csv
    groups, envs, inits = {}, {}, {}
    for name, task in tasks_for(root,suite):
        directory, logs, config = validate_run(root,task)
        group=(name, task['batching'], task['objective'], task['condition'], task['epochs'])
        groups.setdefault(group,[]).append(logs[-1])
        env = config['environment']
        signature = {k:env[k] for k in ('gpu','packages','compute_dtype','expected_revision')}
        if name in envs: assert envs[name] == signature, 'Hardware/software differs within a study'
        envs[name] = signature
        init = json.loads((directory/'initialization.json').read_text())
        if (name,task['seed']) in inits: assert inits[name,task['seed']] == init
        inits[name,task['seed']] = init
    summary=[]
    for key,logs in groups.items():
        assert {r['seed'] for r in logs} == {17,29,43} and len(logs)==3
        summary.append(dict(zip(('suite','batching','objective','condition','epoch'),key),
            gpu=envs[key[0]]['gpu'],paired_accuracy=statistics.mean(r['paired_accuracy'] for r in logs),
            **{f"seed_{r['seed']}":r['paired_accuracy'] for r in logs}))
    write_csv(root/f'replication_{suite}_summary.csv',summary)
    print(json.dumps(summary,indent=2))


def evaluate_test(workdir, python=sys.executable):
    """Reproduce the fixed 15 A30 comparisons; never select recipes from test scores."""
    subprocess.run([str(python), 'scripts/notebook_replication.py', 'test'], cwd=workdir, check=True)


def main():
    root = Path.cwd()
    os.environ.update(json.loads((root/'replication_environment.json').read_text()))
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    mode=sys.argv[1]
    if mode=='train':
        _, task=tasks_for(root,sys.argv[2])[int(sys.argv[3])]
        output=root/task['output']
        if output.exists():
            validate_run(root,task)
            print('Verified completed run; skipping',task['output']); return
        from gpu_diagnostics import args_parser, main as train_main
        train_main(args_parser().parse_args(training_args(task)))
    elif mode=='summarize':
        collect(root,sys.argv[2])
    elif mode=='test-one':
        from evaluate_locked import main as eval_main
        eval_main(Path(sys.argv[2]),int(sys.argv[3]),notebook_gpu=True)
    elif mode=='test':
        from analyze_saved_runs import write_csv
        templates=json.loads((root/'replication/test_recipes.json').read_text())
        tasks=[]
        for template in templates:
            task=next(t for _,t in tasks_for(root,'factorial') if all(t[k]==template[k] for k in ('seed','condition','batching','objective')))
            directory,_,_=validate_run(root,task)
            recipe=f"{task['batching']}_{task['objective']}_ep{task['epochs']}"
            tasks.append(dict(recipe=recipe,target=task['target'],seed=task['seed'],condition=task['condition'],
                training_config=str(directory/'config.json'),checkpoint=str(directory/f"epoch_{task['epochs']}"),
                output=str(root/'experiments/replicated_test'/recipe/str(task['seed'])/task['condition'])))
        path=root/'replication/test_tasks.json'
        if path.exists(): assert json.loads(path.read_text())==tasks
        path.write_text(json.dumps(tasks,indent=2)+'\n')
        results=[]
        for index,task in enumerate(tasks):
            destination=Path(task['output'])
            if destination.exists():
                meta=json.loads((destination/'metadata.json').read_text())
                assert meta['test_completed'] and meta['task']==task and meta['tasks_sha256']==digest(path)
            else:
                subprocess.run([sys.executable, str(root/'scripts/notebook_replication.py'),
                                'test-one', str(path), str(index)], cwd=root, check=True)
            scores=json.loads((destination/'test_sentence_metrics.json').read_text())
            results.append({**{k:task[k] for k in ('recipe','seed','condition')},**scores})
        write_csv(root/'replication_test_results.csv',results)
        print(json.dumps(results,indent=2))
    else: raise ValueError(mode)


if __name__=='__main__': main()
