"""Focused stdlib checks of admission, private source seams and lifecycle binding."""
import ast
from contextlib import contextmanager
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import e2b_offpolicy_admission_v1 as admission
import e2b_offpolicy_learner_v1 as learner
import e2b_offpolicy_parent_v1 as parent

HERE=Path(__file__).resolve().parent
JOBS=HERE.parents[2]/'benchmarks/results/training_perf/gpu_queue/jobs'


class Entry(unittest.TestCase):
    def test_protocol_rejects_before_any_source_framework_or_transport(self):
        with patch.object(admission,'load',side_effect=AssertionError('framework/source dispatch occurred')):
            for protocol in (None,'legacy_onpolicy',admission.PROTOCOL):
                packet={'optimization_protocol':protocol,'identity':{'optimization_protocol':'legacy_onpolicy'}}
                with self.assertRaisesRegex(ValueError,'Explicit NEW provisional'):admission.preflight(packet,{})
        self.assertNotIn('torch',sys.modules)

    def test_all_core_calls_bind_explicit_protocol(self):
        calls=[]
        api=SimpleNamespace(PROTOCOL=admission.PROTOCOL,ARITHMETIC=admission.ARITHMETIC,
            expected_actor_shapes=lambda config:config)
        names=('native','validate_group','train_one_group','save_resume','restore_resume',
            'export_actor_adapter','full_cycle','validate_observed_density')
        for name in names:setattr(api,name,lambda *args,_name=name,**kwargs:calls.append((_name,args,kwargs)))
        with patch.object(learner,'load',return_value=api):
            bound=learner.core()
            for name in names:getattr(bound,name)('unchanged-positional',original_q='actual')
        self.assertEqual([c[0] for c in calls],list(names))
        for _,args,kwargs in calls:
            self.assertEqual(args,('unchanged-positional',));self.assertEqual(kwargs,
                {'original_q':'actual','protocol':admission.PROTOCOL})

    def test_parent_inverse_source_preserves_original_lifecycle(self):
        v4=admission.load(parent.SOURCE,'_entry_test_v4');code=parent.lifecycle_source()
        code=code.replace("'e2b_prospective_offpolicy_parent_v1'","'e2b_full_cycle_parent_v4'")
        code=code.replace('run = _offpolicy_collect','from e2b_public_episode_worker_v2 import run')
        code=code.replace("_offpolicy_parent_write(self.output/'full-cycle-parent.json', result)",
            "owner.write(self.output/'full-cycle-parent.json', result)")
        self.assertEqual(ast.dump(ast.parse(code)),ast.dump(ast.parse(v4.lifecycle_source())))
        prepared=parent.prepared();self.assertIs(prepared.learner,learner)
        self.assertEqual(prepared.LEARNER,HERE/'e2b_offpolicy_learner_v1.py')
        self.assertNotIn('torch',sys.modules)

    def test_learner_original_update_math_and_context_lifetime(self):
        original=admission.load(learner.SOURCE,'_entry_test_original');prepared=learner.prepared()
        for name in ('_run_admitted','represented_state','adapter_weights','load_adapter','state','run'):
            self.assertEqual(getattr(prepared,name).__code__.co_code,getattr(original,name).__code__.co_code)
        events=[]
        @contextmanager
        def context():
            events.append('enter');yield [];events.append('exit')
        prepared.preflight=lambda packet,doc:events.append('preflight')
        prepared.core=lambda:SimpleNamespace(native=lambda:SimpleNamespace(arithmetic_context=context))
        prepared._run_admitted=lambda args,packet,doc:events.append('update/export')
        with tempfile.TemporaryDirectory() as directory:
            prepared.run(SimpleNamespace(output=Path(directory),phase='update'),{}, {})
            result=json.loads((Path(directory)/'arithmetic-context.json').read_text())
        self.assertEqual(events,['preflight','enter','update/export','exit'])
        self.assertEqual(result['optimization_protocol'],admission.PROTOCOL)
        self.assertEqual(result['arithmetic_mode'],admission.ARITHMETIC)

    def test_private_collector_keeps_actual_payload_and_new_gate(self):
        seen=[];original=SimpleNamespace(run=lambda *args:seen.append((args,original.core,original.preflight)))
        with patch('e2b_public_episode_worker_v2.prepared',return_value=original):
            packet={'untouched':'actual q'};parent.collector_run(packet,3,Path('/unused'))
        self.assertEqual(seen[0][0],(packet,3,Path('/unused')))
        self.assertIs(seen[0][1],learner.core);self.assertIs(seen[0][2],admission.preflight)
        self.assertNotIn('torch',sys.modules)

    def test_original_completion_recipe_is_explicitly_changed_to_actual_chat_observer(self):
        proof=json.loads((JOBS/'e2b_actual_chat_adapter_offpolicy_v1/independent-adapter-offpolicy-readout-v2.json').read_text())
        tested=parent.original_actor_packet(proof);overrides=list(tested['actor_overrides'])
        self.assertNotEqual(overrides,proof['actor_recipe']['math_overrides'])
        overrides[overrides.index('--worker-extension-cls')+1]='e2b_cycle_runtime_witness_v1.CycleWitness'
        self.assertEqual(overrides,proof['actor_recipe']['math_overrides'])

    def test_actual_numeric_evidence_requires_both_forward_and_backward(self):
        head=JOBS/'e2b_actual_native_head_numerical_v3/worker/head-numerical.json'
        geometry=HERE/'e2b-attention-geometry-v2-numerical-admission.json'
        report=json.loads(geometry.read_text());sources=dict(report['source_sha256'])
        for path in (HERE/'e2b_attention_geometry_v2_readout.py',HERE/'e2b_attention_geometry_v2_admission_prepare.py',
            HERE/'e2b_fp32_head_autograd_v1.py',
            HERE/'e2b_stable_selected_logprob_v1.py'):sources[str(path)]=admission.sha(path)
        packet={'source_sha256':sources,'numerical_qualification':{
            'head':{'path':str(head),'sha256':admission.sha(head)},
            'geometry':{'path':str(geometry),'sha256':admission.sha(geometry)}}}
        self.assertFalse(admission.numerical(packet)['whole_model_backward_qualified'])
        actual=admission.pinned
        def corrupt(link):
            value=actual(link)
            if link['path']==str(head):value['variants']['stable_FP32_M32']['hidden_VJP']['passed']=False
            return value
        with patch.object(admission,'pinned',side_effect=corrupt),patch.object(admission,'_NUMERICAL',None):
            with self.assertRaisesRegex(ValueError,'same-upstream hidden VJP'):admission.numerical(packet)
        self.assertNotIn('torch',sys.modules)

    def test_cached_hash_rejects_changed_immutable_artifact(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'proof.json';path.write_text('{"value":1}')
            digest=admission.sha(path);link={'path':str(path),'sha256':digest}
            path.write_text('{"value":2}')
            with self.assertRaisesRegex(ValueError,'Retained source/proof changed'):admission.pinned(link)
            with patch.object(admission,'_CACHE_MIN_BYTES',0):
                digest=admission.sha(path);self.assertEqual(admission.sha(path),digest)
                replacement=path.with_name('replacement');replacement.write_text('{"value":2}')
                replacement.replace(path)
                with self.assertRaisesRegex(ValueError,'changed after validation'):admission.sha(path)


if __name__=='__main__':unittest.main(verbosity=2)
