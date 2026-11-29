#!/usr/bin/env python3
"""Audit the frozen six-run staged experiment and report all dev endpoints."""
from collections import defaultdict
import json
import math
from pathlib import Path
import random
import shutil
import statistics as st

from analyze_saved_runs import interval, metrics, paired, read_jsonl, write_csv
from analyze_decision_margins import decompose
from summarize_additive_experiment import digest, SCORES
from training_interventions import make_batches

ROOT=Path('reports/gpu/staged')
SEEDS=(17,29,43)
CONDITIONS=('target_only','target_plus_multilingual')


def main():
    tasks=json.loads((ROOT/'tasks.json').read_text())
    assert len(tasks)==6 and {(t['seed'],t['condition']) for t in tasks}=={(s,c) for s in SEEDS for c in CONDITIONS}
    dev=read_jsonl('midi_manifests/Javanese_dev.jsonl')
    logs_all, margins, checkpoints, batches_audit=[],[],[],[]
    configs,initializations,predictions,batch_vectors={},{},{},{}
    for task in tasks:
        paths=list(Path(task['output']).rglob('epochs.json'))
        assert len(paths)==1, task
        directory=paths[0].parent
        config=json.loads((directory/'config.json').read_text())
        logs=json.loads(paths[0].read_text())
        assert [r['epoch'] for r in logs]==list(range(1,7))
        for field in ('target','seed','condition','learning_rate','epochs','batching','objective','epoch_learning_rates','reset_optimizer_epochs'):
            assert config[field]==task[field],field
        for field,value in dict(batch_size=8,rank=8,alpha=16,dropout=.05,weight_decay=.01,max_grad_norm=1.,schedule='per_epoch',deterministic=True).items():
            assert config[field]==value,field
        assert config['dev_sha256']==digest('midi_manifests/Javanese_dev.jsonl')
        manifest=Path(task['manifest_dir'])/f"Javanese_{task['seed']}_{task['condition']}.jsonl"
        assert config['train_sha256']==digest(manifest)
        env=config['environment']
        assert env['gpu']=='NVIDIA A40' and env['gpu_total_memory_gib']>40 and env['deterministic_algorithms']
        key=(task['seed'],task['condition'])
        configs[key]=config
        initializations[key]=json.loads((directory/'initialization.json').read_text())
        batches=json.loads((directory/'batches.json').read_text())
        assert len(batches)==60
        rng=random.Random(task['seed'])
        assert [m['path'] for m in config['epoch_manifests']]==task['epoch_manifests']
        dest=ROOT/'runs'/Path(task['output']).name
        dest.mkdir(parents=True,exist_ok=True)
        for name in ('config.json','epochs.json','batches.json','initialization.json'):
            shutil.copy2(directory/name,dest/name)
        for epoch,(manifest,log) in enumerate(zip(config['epoch_manifests'],logs),1):
            rows=read_jsonl(manifest['path'])
            assert manifest['sha256']==digest(manifest['path'])
            assert len(rows)==manifest['rows']==(50 if epoch<=3 else 100)
            actual=[b for b in batches if b['epoch']==epoch]
            expected=make_batches(rows,rng,'random')
            assert [b['indices'] for b in actual]==expected
            assert [b['step'] for b in actual]==list(range(1,len(expected)+1))
            for b in actual:
                assert math.isfinite(b['loss'])
                for label in ('literal','figurative'):
                    assert b[label]==sum(rows[i]['label']==label for i in b['indices'])
            batch_vectors[key,epoch]=[(b['indices'],b['literal'],b['figurative']) for b in actual]
            before=[[],[7],[14],[],[13],[26]][epoch-1]
            after=[[7],[14],[21],[13],[26],[39]][epoch-1]
            assert log['optimizer_steps_before']==before and log['optimizer_steps_after']==after
            assert log['optimizer_reset']==(epoch==4)
            assert log['lr']==task['epoch_learning_rates'][epoch-1]
            batches_audit.append(dict(seed=task['seed'],condition=task['condition'],epoch=epoch,
                rows=len(rows),updates=len(actual),lr=log['lr'],optimizer_reset=log['optimizer_reset'],
                optimizer_steps_before=before,optimizer_steps_after=after))
            cp=directory/f'epoch_{epoch}'
            pred=read_jsonl(cp/'dev_sentence_predictions.jsonl')
            assert [(r['language'],r['idiom_key'],r['label']) for r in pred]==[(r['language'],r['idiom_key'],r['label']) for r in dev]
            assert all(math.isfinite(v) for r in pred for v in r['label_scores'].values())
            assert all(r['prediction']==max(r['label_scores'],key=r['label_scores'].get) for r in pred)
            saved=json.loads((cp/'dev_sentence_metrics.json').read_text())
            for k,v in metrics(pred).items():
                assert math.isclose(v,saved[k],abs_tol=1e-12) and math.isclose(v,log[k],abs_tol=1e-12)
            predictions[*key,epoch]=pred
            margins.append(dict(seed=task['seed'],condition=task['condition'],epoch=epoch,**decompose(pred)))
            output=dest/f'epoch_{epoch}'
            output.mkdir(exist_ok=True)
            for name in ('dev_sentence_predictions.jsonl','dev_sentence_metrics.json'):
                shutil.copy2(cp/name,output/name)
        adapter=directory/'epoch_6/adapter'
        assert (adapter/'adapter_model.safetensors').is_file()
        checkpoints.append(dict(seed=task['seed'],condition=task['condition'],adapter=str(adapter),
            config=str(directory/'config.json'),config_sha256=digest(directory/'config.json')))
        logs_all.extend(logs)
    for seed in SEEDS:
        assert initializations[seed,CONDITIONS[0]]==initializations[seed,CONDITIONS[1]]
        for epoch in range(1,7):
            assert batch_vectors[(seed,CONDITIONS[0]),epoch]==batch_vectors[(seed,CONDITIONS[1]),epoch]
    environments=[c['environment'] for c in configs.values()]
    for field in ('expected_revision','packages','compute_dtype','label_ids','notebook_sha256','runner_sha256','phase_implementation_sha256','batching_implementation_sha256','cublas_workspace'):
        assert all(e[field]==environments[0][field] for e in environments),field
    summary=[]
    for condition in CONDITIONS:
        for epoch in range(1,7):
            group=[r for r in logs_all if r['condition']==condition and r['epoch']==epoch]
            assert len(group)==3
            summary.append(dict(condition=condition,epoch=epoch,
                **{k:st.mean(r[k] for r in group) for k in (*SCORES,'train_loss')},
                **{f"seed_{r['seed']}":r['paired_accuracy'] for r in group}))
    final={(s,c):predictions[s,c,6] for s in SEEDS for c in CONDITIONS}
    for seed in SEEDS:
        for c in ('target_only','target_repeat150','additive_multilingual'):
            path=Path('reports/gpu/additive/runs')/f'Javanese_{seed}_{c}'
            prior=json.loads((path/'config.json').read_text())['environment']
            for field in ('gpu','expected_revision','packages','compute_dtype','label_ids','notebook_sha256','batching_implementation_sha256','cublas_workspace'):
                assert prior[field]==environments[0][field],field
            assert json.loads((path/'initialization.json').read_text())==initializations[seed,CONDITIONS[0]]
            final[seed,'prior_'+c]=read_jsonl(path/'epoch_3/dev_sentence_predictions.jsonl')
    comparisons=[]
    for control in ('target_only','prior_target_only','prior_target_repeat150','prior_additive_multilingual'):
        delta=defaultdict(list)
        seed_deltas={}
        for seed in SEEDS:
            a,b=[paired(final[seed,c],[r['prediction'] for r in final[seed,c]]) for c in ('target_plus_multilingual',control)]
            assert a.keys()==b.keys()
            seed_deltas[f'seed_{seed}_delta']=st.mean(a[k]-b[k] for k in a)
            for k in a:delta[k].append(a[k]-b[k])
        mean,low,high=interval([st.mean(v) for v in delta.values()])
        comparisons.append(dict(treatment='target_plus_multilingual',control=control,mean_delta=mean,
            bootstrap_low=low,bootstrap_high=high,**seed_deltas))
    review=[]
    for i,source in enumerate(dev):
        row={k:source[k] for k in ('language','idiom_key','label','sentence')}
        for (seed,c),pred in final.items():
            assert (pred[i]['idiom_key'],pred[i]['label'])==(source['idiom_key'],source['label'])
            row[f'{c}_seed_{seed}']=pred[i]['prediction']
        row.update(human_error_category='',human_notes='')
        review.append(row)
    for name,rows in (('epochs',logs_all),('summary',summary),('comparisons',comparisons),('batch_audit',batches_audit),
                      ('decision_margins',margins),('dev_error_review',review),('checkpoints',checkpoints)):
        write_csv(ROOT/f'{name}.csv',rows)
    audit=dict(training_runs=6,checkpoint_metrics=36,prediction_records=sum(map(len,predictions.values())),
        metrics_recomputed=True,all_argmaxes_match=True,all_finite=True,optimizer_resets_verified=True,
        identical_initialization_within_seed=True,batch_indices_and_label_counts_match=True,full_a40_only=True,
        test_evaluated=False,protocol_hashes={n:digest(ROOT/n) for n in ('protocol.json','tasks.json')},
        actual_runner_hashes=sorted({e['runner_sha256'] for e in environments}))
    assert audit['prediction_records']==1368 and len(audit['actual_runner_hashes'])==1
    (ROOT/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    print(json.dumps(dict(final=[r for r in summary if r['epoch']==6],comparisons=comparisons,audit=audit),indent=2))


if __name__=='__main__':main()
