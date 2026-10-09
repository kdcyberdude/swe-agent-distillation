"""Source-only arithmetic binding checks; no real Torch/model/GPU imports."""
import ast
import copy
import importlib.util
import inspect
import json
from pathlib import Path
import resource
import sys
import time
import types
import unittest
from unittest.mock import patch

HERE=Path(__file__).resolve().parent

def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    result=importlib.util.module_from_spec(spec);spec.loader.exec_module(result);return result

old=load('_offpolicy_v1_review',HERE/'e2b_offpolicy_cycle_core_v1.py')
new=load('_offpolicy_v2_review',HERE/'e2b_offpolicy_cycle_core_v2.py')


class BindingTests(unittest.TestCase):
    def test_native_AST_only_import_identity_and_docstring_changed(self):
        source=ast.parse((HERE/'e2b_grpo_native_v4.py').read_text())
        changed=ast.parse((HERE/'e2b_grpo_native_v5.py').read_text());changed.body[0]=source.body[0]
        count={'import':0,'arithmetic':0}
        for node in ast.walk(changed):
            if isinstance(node,ast.Import):
                for alias in node.names:
                    if alias.name=='e2b_attention_candidate_v2_integration':alias.name='e2b_attention_candidate_v1_integration';count['import']+=1
            if isinstance(node,ast.Constant) and node.value==new.ARITHMETIC:node.value=old.ARITHMETIC;count['arithmetic']+=1
        self.assertEqual(count,{'import':1,'arithmetic':1})
        self.assertEqual(ast.dump(changed,include_attributes=False),ast.dump(source,include_attributes=False))

    def test_private_train_and_lifecycle_AST_unchanged_except_identity_versions(self):
        actual=new._basis.original_tree();expected=old.original_tree()
        identities={getattr(new,key):getattr(old,key) for key in ('GROUP_KIND','CYCLE_KIND','RESUME_FORMAT','ADAPTER_KIND')}
        for node in ast.walk(actual):
            if isinstance(node,ast.Constant) and isinstance(node.value,str) and node.value in identities:node.value=identities[node.value]
        self.assertEqual(ast.dump(actual,include_attributes=False),ast.dump(expected,include_attributes=False))

    def test_old_core_namespace_and_pins_remain_separate(self):
        original=old._private();before=dict(original.PINS)
        bound=new._private()
        self.assertIsNot(original,bound);self.assertIsNot(old,new._basis)
        self.assertEqual(original.ARITHMETIC,old.ARITHMETIC)
        self.assertEqual(bound.ARITHMETIC,new.ARITHMETIC)
        self.assertEqual(original.PINS,before)
        self.assertTrue(all(path in bound.PINS and path not in original.PINS for path in new.NEW_PINS))
        self.assertEqual(old.sha(old.SOURCE) if hasattr(old,'SOURCE') else old.sha(new.SOURCE),new.SOURCE_SHA)

    def test_mandatory_keyword_facade_checks_before_native(self):
        for name in ('native','validate_group','train_one_group','save_resume','restore_resume','export_actor_adapter','full_cycle','validate_observed_density'):
            fn=getattr(new,name);parameter=inspect.signature(fn).parameters['protocol']
            self.assertEqual(parameter.kind,inspect.Parameter.KEYWORD_ONLY)
            self.assertIs(parameter.default,inspect.Parameter.empty)
            self.assertEqual(inspect.signature(fn),inspect.signature(getattr(old,name)))
            self.assertIs(fn.__globals__,new._basis.__dict__)
        with patch.object(new._basis,'_private',side_effect=AssertionError('native imported')):
            with self.assertRaisesRegex(ValueError,'protocol'):new.native(protocol='legacy')
            with self.assertRaisesRegex(ValueError,'identity'):new.save_resume(None,None,None,identity={},cycle_id='unit',steps=0,protocol=new.PROTOCOL)
        self.assertNotIn('torch',sys.modules)

    def test_actual_private_loader_selects_new_helper_unchanged_factory(self):
        value=new._private();calls=[];sentinel=object()
        helper=types.SimpleNamespace(ARITHMETIC=new.ARITHMETIC,**{name:sentinel for name in ('make_policy','objective','score_selected_actions','segment_loss','arithmetic_context','require_arithmetic_context')})
        factory=types.SimpleNamespace(BASE='original_pinned_base',CONFIG_SHA256='original_config_sha')
        def module(path,name):
            calls.append(path)
            return helper if path.endswith('native_v5.py') else factory
        with patch.object(value,'module',side_effect=module):
            result=new.native(protocol=new.PROTOCOL)
        self.assertEqual(calls,['benchmarks/training_perf/research/e2b_grpo_native_v5.py','benchmarks/training_perf/research/e2b_grpo_native_v2.py'])
        self.assertIs(result.objective,sentinel);self.assertIs(result.segment_loss,sentinel)
        self.assertEqual(result.BASE,factory.BASE);self.assertEqual(result.CONFIG_SHA256,factory.CONFIG_SHA256)
        helper.ARITHMETIC=old.ARITHMETIC
        with patch.object(value,'module',side_effect=module),self.assertRaisesRegex(ValueError,'arithmetic identity'):
            new.native(protocol=new.PROTOCOL)
        helper.ARITHMETIC=new.ARITHMETIC
        with patch.dict(new.NEW_PINS,{next(iter(new.NEW_PINS)):'0'*64}),patch.object(value,'module',side_effect=AssertionError('unpinned helper loaded')),self.assertRaisesRegex(ValueError,'dependency changed'):
            new.native(protocol=new.PROTOCOL)


if __name__=='__main__':
    started=time.monotonic();result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(BindingTests))
    assert 'torch' not in sys.modules
    paths=[HERE/'e2b_grpo_native_v4.py',HERE/'e2b_grpo_native_v5.py',new.SOURCE,HERE/'e2b_offpolicy_cycle_core_v2.py',Path(__file__),HERE/'e2b_attention_candidate_v2_integration.py',HERE/'e2b-offpolicy-cycle-core-v1-cpu-proof-v2.json',HERE/'e2b-shared-KV-reduction-independent-source-review-v1.json']
    proof={'schema':'e2b_offpolicy_core_v2_source_binding_CPU_proof_v1','status':'PASS' if result.wasSuccessful() else 'FAIL',
        'tests_run':result.testsRun,'failures':len(result.failures),'errors':len(result.errors),
        'seconds':time.monotonic()-started,'max_RSS_MiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
        'CPU_affinity':sorted(__import__('os').sched_getaffinity(0)),'framework_imported':False,'GPU_jobs_launched':0,
        'original_source_unchanged':old.sha(old.ORIGINAL)==old.ORIGINAL_SHA,'sealed_v1_source_unchanged':old.sha(new.SOURCE)==new.SOURCE_SHA,
        'new_ARITHMETIC':new.ARITHMETIC,'optimization_protocol':new.PROTOCOL,
        'new_group_kind':new.GROUP_KIND,'new_resume_format':new.RESUME_FORMAT,'new_adapter_kind':new.ADAPTER_KIND,'new_cycle_kind':new.CYCLE_KIND,
        'source_sha256':{str(p):old.sha(p) for p in paths},
        'reused_protocol_proof':'Eight focused v1 tests remain applicable: original formula/source inverse, clipping/source/count/saturation, objective dispatch restoration and zero-variance execution. No repeat numerical campaign.',
        'scope':'Conditional source binding only; component numerical evidence is separate, whole-model/GRPO quality remains unmeasured. Root owns admission.',
        'training_quality':'unmeasured'}
    output=HERE/'e2b-offpolicy-cycle-core-v2-cpu-proof-v2.json'
    with output.open('x') as stream:json.dump(proof,stream,indent=2);stream.write('\n')
    print(json.dumps(proof));sys.exit(0 if result.wasSuccessful() else 1)
