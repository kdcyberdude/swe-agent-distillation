"""Bounded fresh restore source/state fixtures, without model or CUDA work."""
import ast
import copy
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB / 'adapters'), str(LAB / 'orchestration')]
import native_CURRENT_shared_MLP_stream_fresh_restore_worker_v1 as fresh
import launch_native_CURRENT_shared_MLP_stream_fresh_parent_v1 as parent
import torch

class CPU(unittest.TestCase):
    def setUp(self):
        self.assertEqual(os.environ['CUDA_VISIBLE_DEVICES'], '')
        self.assertFalse(torch.cuda.is_initialized())
    def tearDown(self): self.assertFalse(torch.cuda.is_initialized())

    def test_original_full_restore_run_inverse_AST(self):
        tree = copy.deepcopy(fresh._tree)
        counts = {'mode':0,'import':0}
        for node in ast.walk(tree):
            if not hasattr(node,'body') or not isinstance(node.body,list): continue
            for index, child in reversed(list(enumerate(node.body))):
                if isinstance(child,ast.Expr) and ast.unparse(child)=='restore_mode()':
                    node.body.pop(index); counts['mode'] += 1
                elif isinstance(child,ast.Import) and ast.unparse(child)=='import resum_grpo_training_native_value_v6 as learner':
                    counts['import'] += 1
        # The original import is nested within _bound_run, before rank setup.
        original = fresh.original_restore._run_tree
        for original_node in ast.walk(original):
            if not hasattr(original_node,'body') or not isinstance(original_node.body,list): continue
            for index, child in enumerate(original_node.body):
                if isinstance(child,ast.Import) and len(child.names)==1 and child.names[0].name=='resum_grpo_training_native_value_v6':
                    target = next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name==original_node.name) if isinstance(original_node,ast.FunctionDef) else None
                    self.assertIsNotNone(target)
                    target.body.insert(index,copy.deepcopy(child)); counts['import'] += 1
        self.assertEqual(counts,{'mode':1,'import':1})
        self.assertEqual(ast.dump(tree,include_attributes=False),ast.dump(original,include_attributes=False))

    def test_original_preflight_inverse_AST(self):
        tree = copy.deepcopy(fresh._original_CURRENT_preflight)
        # The callable is generated; reconstruct its declared tree from source transformation.
        original = copy.deepcopy(fresh.original_restore._preflight_tree)
        changed = copy.deepcopy(original); changed.body[0].name='_original_CURRENT_preflight'
        counts={'kind':0,'prepare':0}
        for node in ast.walk(changed):
            if isinstance(node,ast.Constant) and node.value=='resum_grpo_training_native_value_v6':
                node.value=fresh.current.DELTA['kind']; counts['kind']+=1
            if not hasattr(node,'body') or not isinstance(node.body,list):continue
            for index,child in reversed(list(enumerate(node.body))):
                if isinstance(child,ast.Expr) and ast.unparse(child)=='restore_source_gate(manifest)':
                    node.body.insert(index+1,ast.parse('prepare_learner(manifest)').body[0]);counts['prepare']+=1
        self.assertEqual(counts,{'kind':1,'prepare':1})
        compile(ast.fix_missing_locations(changed),fresh.__file__,'exec')
        self.assertEqual(fresh._changes,{'import':1,'mode':1})

    def test_live_namespace_and_original_fresh_bindings(self):
        namespace={'_GROUP':None,'configure_policy_factory':'original','restore_resume':'original'}
        proxy=fresh.NamespaceLearner(namespace)
        proxy._GROUP={'actual':True}
        namespace['_NATIVE_VALUES']={'live':True}
        self.assertEqual(proxy._GROUP,{'actual':True});self.assertEqual(proxy._NATIVE_VALUES,{'live':True})
        source=Path(fresh.__file__).read_text()
        self.assertIn("namespace['configure_policy_factory'] = _fresh_runtime._configure",source)
        self.assertIn("namespace['restore_resume'] = _fresh_runtime._restore",source)
        self.assertNotIn('shared_frozen_native_provider',source)

    def test_current_history_change_refused_before_state_payloads(self):
        state=json.loads((LAB/'experiments/RESUMNATIVEK6UPDATE5/updated/training_state.json').read_text())
        state['contract']={'fixture':True};state['source_sha256']={'fixture':'hash'}
        state['policy_version']='native-p5-controlled-proof'
        state['runtime_contract']['next_policy_version']='native-p5-controlled-proof'
        fake=SimpleNamespace(CONTRACT=state['contract'],verify_resume=lambda *a:self.fail('Forbidden state payload read'))
        state['applied_prepared_sha256'][0]='0'*64
        compatibility={'applied_prepared_sha256':['1'*64]*4}
        with patch.object(fresh,'learner',fake),patch.object(fresh,'_fresh_runtime',SimpleNamespace(manifest={'original_resume_compatibility':{}})),\
             patch.object(fresh.controls,'read_json',return_value={'source_sha256':state['source_sha256']}),\
             patch.object(fresh.current,'checked',return_value=compatibility):
            with self.assertRaisesRegex(ValueError,'four original consumed'):fresh.checkpoint_identity(state,state['source_sha256'],state['contract'],state['applied_prepared_sha256'][-1],Path('/CPU_fixture'))

    def test_default_dry_and_exact_parent_seams(self):
        result=parent.build(SimpleNamespace(update=None,execute=False))
        self.assertIsNone(result[0]);self.assertFalse(result[1]['launch_admitted'])
        self.assertEqual(parent._counts,{'packet':1,'review':1,'runtime':1,'port_int':2,'port_arg':1,'manifest':1})
        self.assertEqual(parent.worker.WORKER if hasattr(parent.worker,'WORKER') else Path(parent.worker.__file__),parent.WORKER)

if __name__=='__main__':unittest.main()
