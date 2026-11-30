import ast
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from build_team_handoff import bundle
from notebook_replication import prepare,tasks_for,training_args
from gpu_diagnostics import args_parser


class ReplicationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.sources,cls.packed,cls.digest,cls.inputs=bundle()

    def test_self_contained_inputs_and_every_task(self):
        with tempfile.TemporaryDirectory() as directory,patch.dict(os.environ):
            root=prepare(Path(directory)/'replica',self.sources,self.packed,self.digest)
            for suite,count in [('factorial',24),('paired',6),('longer',6),('additive',15),('staged',6),('all',57)]:
                tasks=tasks_for(root,suite);self.assertEqual(len(tasks),count)
                for _,task in tasks:
                    args=args_parser().parse_args(training_args(task))
                    self.assertTrue(args.notebook_gpu and args.deterministic)
                    manifest=Path(task.get('manifest_dir','midi_manifests'))/f"{task['target']}_{task['seed']}_{task['condition']}.jsonl"
                    self.assertTrue((root/manifest).is_file())
                    for p in task.get('epoch_manifests',[]):self.assertTrue((root/p).is_file())
                    self.assertEqual(args.epoch_learning_rates,task.get('epoch_learning_rates'))
                    self.assertEqual(args.reset_optimizer_epochs,task.get('reset_optimizer_epochs',[]))
            self.assertFalse(list(root.rglob('*.sbatch')))
            for name,text in self.sources.items():self.assertEqual((root/name).read_bytes(),text.encode())
            self.assertEqual(prepare(root,self.sources,self.packed,self.digest),root)
            (root/'scripts/gpu_diagnostics.py').write_text('changed')
            with self.assertRaises(FileExistsError):prepare(root,self.sources,self.packed,self.digest)

    def test_exact_scoring_functions_and_decorators(self):
        def functions(nb):
            result={}
            for c in nb['cells']:
                if c['cell_type']=='code':
                    for n in ast.parse(''.join(c['source'])).body:
                        if isinstance(n,ast.FunctionDef):result[n.name]=ast.dump(n,include_attributes=False)
            return result
        source=functions(json.loads(Path('CS_577.ipynb').read_text()))
        packed=functions(json.loads(self.inputs['CS_577.ipynb']))
        self.assertEqual(len(packed),5)
        for name,node in packed.items():self.assertEqual(node,source[name])

    def test_model_cache_is_local(self):
        with tempfile.TemporaryDirectory() as directory,patch.dict(os.environ):
            root=prepare(Path(directory)/'replica',self.sources,self.packed,self.digest)
            for name in ('HF_HOME','HF_HUB_CACHE','XDG_CACHE_HOME','TORCH_HOME','TRITON_CACHE_DIR','CUDA_CACHE_PATH','PIP_CACHE_DIR'):
                self.assertTrue(Path(os.environ[name]).is_relative_to(root))


if __name__=='__main__':unittest.main()
