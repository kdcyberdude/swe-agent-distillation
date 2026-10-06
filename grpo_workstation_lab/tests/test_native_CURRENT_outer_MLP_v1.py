"""New CURRENT scope, routing and metadata seams only; no payload or GPU actions."""
import ast
import copy
from contextlib import contextmanager
import dis
import json
import os
from pathlib import Path
import subprocess
import sys
from types import FunctionType,SimpleNamespace
import unittest
from unittest.mock import patch

LAB=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(LAB/'adapters'),str(LAB/'orchestration'),str(LAB/'tests')]
import native_CURRENT_outer_MLP_gate_v1 as gate
import native_CURRENT_outer_MLP_runtime_v1 as runtime
import native_CURRENT_outer_MLP_update_v1 as entry
import launch_native_CURRENT_outer_MLP_parent_v1 as parent
import root_verify_actual_native_CURRENT_outer_MLP_cycle_v1 as reader
import test_native_CURRENT_shared_MLP_stream_parent_v1 as parent_fixture


class CPU(unittest.TestCase):
    def test_actual_closed_component_and_missing_new_review_refuse(self):
        evidence=gate.component_evidence()
        self.assertFalse(evidence['whole_model_qualified'])
        self.assertEqual(evidence['actual_component_closed'],gate.CLOSED)
        with patch.object(gate,'checked',return_value={'status':'failed'}),self.assertRaises((ValueError,KeyError)):
            gate.component_evidence()
        with patch.object(vars(gate)['__gate_source'],'source_gate',return_value={'source_sha256':{}}),self.assertRaises((ValueError,KeyError)):
            gate.source_gate({'outer_MLP_execution':{'profile':gate.PROFILE}})

    def test_effective_24_round_scope_complete_lengths_FSDP_guard_and_restoration(self):
        import torch
        import qat_short_outer_checkpoint_MLP_v2 as outer
        import test_qat_short_outer_checkpoint_MLP_v1 as fixture
        events=[]
        with patch.object(fixture,'candidate',outer):policy=fixture.Fixture().policy
        cls=type('FSDPGemma4TextDecoderLayer',(outer.FSDPModule,outer.Gemma4TextDecoderLayer),{})
        for layer in policy.text_model.layers:layer.__class__=cls
        lengths=[2,512,1024,1025,8534]*28
        rollouts=[SimpleNamespace(segments=[SimpleNamespace(input_ids=(0,)*length) for length in lengths[index::6]]) for index in range(6)]
        @contextmanager
        def stream_scope(*args,**kwargs):
            events.append('streams_enter');state={'all61_original_configs_restored':False}
            try:yield state
            finally:state['all61_original_configs_restored']=True;events.append('streams_fenced')
        @contextmanager
        def cache_scope(*args):
            events.append('cache_enter')
            try:yield
            finally:events.append('cache_exit')
        @contextmanager
        def observer_scope(*args):
            self.assertTrue(all(layer.mlp.forward.__func__ is outer._CHUNK_FORWARD for layer in policy.text_model.layers))
            events.append('observer_enter')
            try:yield {'prepared_buffers':list(range(240))}
            finally:events.append('observer_exit')
        calls=[]
        obj=runtime.CurrentRuntime.__new__(runtime.CurrentRuntime)
        obj.initial={};obj.closed=False;obj.loop=None;obj.rounds=0;obj.selected=[];obj.storage=object()
        obj.args=SimpleNamespace(controlled_arm='candidate');obj.manifest={};obj.observer=SimpleNamespace(scope=observer_scope)
        obj.namespace={'_GROUP':{'rollouts':rollouts},'old':SimpleNamespace(resum=SimpleNamespace(selected_logprobs=lambda *a:None))}
        def backward(*args):
            calls.append(1);obj.selected.append({})
            self.assertTrue(all(layer.mlp.forward.__func__ is outer._CHUNK_FORWARD for layer in policy.text_model.layers))
        obj._backward=backward;obj.require_ready_unchanged=lambda:events.append('ready_checked')
        modules={'BASE_shared_host_MLP_eight_stream_attention_caller_v1':SimpleNamespace(attention_scope=stream_scope,require_closed=lambda:events.append('stream_closed_guard')),
            'qat_bf16_recomputed_policy_v25_shared_host_mlp_cache_v1':SimpleNamespace(backward_scope=cache_scope,clear_before_step=lambda storage:events.append('cache_empty_guard'))}
        actual_scope=outer.short_outer_checkpoint_mlp_scope
        seen=[]
        @contextmanager
        def capture(policy,complete_group_lengths,**kwargs):
            seen.extend(complete_group_lengths)
            with actual_scope(policy,complete_group_lengths,**kwargs) as state:yield state
        with patch.dict(sys.modules,modules),patch.object(gate,'source_gate',return_value={}), \
                patch.dict(outer.get_cls_to_fsdp_cls(),{outer.Gemma4TextDecoderLayer:cls}),patch.object(outer,'short_outer_checkpoint_mlp_scope',capture):
            for index in range(24):obj.backward(policy,None,None,0.,'CPU_fixture')
            self.assertFalse(obj.outer_mlp_state['closed'])
            obj.close_backward()
        self.assertEqual(sorted(seen),sorted(lengths));self.assertEqual(len(seen),140);self.assertEqual(len(calls),24)
        self.assertEqual(events[:3],['streams_enter','cache_enter','observer_enter'])
        self.assertTrue(obj.closed and obj.outer_mlp_state['all_original_forwards_restored'])
        self.assertTrue(all('forward' not in vars(layer.mlp) for layer in policy.text_model.layers))
        self.assertLess(events.index('streams_fenced'),events.index('cache_empty_guard'))
        self.assertFalse(torch.cuda.is_initialized())

    def test_exact_inverse_scope_and_preclip_AST(self):
        changed=copy.deepcopy(runtime._backward_tree)
        for node in ast.walk(changed):
            if hasattr(node,'body') and isinstance(node.body,list):
                node.body[:]=[statement for statement in node.body if not
                    (isinstance(statement,ast.Import) and any(alias.name=='qat_short_outer_checkpoint_MLP_v2' for alias in statement.names)) and not
                    (isinstance(statement,ast.Assign) and ast.unparse(statement.targets[0])=='self.outer_mlp_state')]
        self.assertEqual(ast.dump(changed,include_attributes=False),ast.dump(vars(runtime)['__runtime_source'].method_tree('backward'),include_attributes=False))
        changed=copy.deepcopy(runtime._before_tree)
        for node in ast.walk(changed):
            if isinstance(node,ast.Dict):
                for index in reversed(range(len(node.keys))):
                    if isinstance(node.keys[index],ast.Constant) and node.keys[index].value=='actual_outer_MLP_scope':
                        node.keys.pop(index);node.values.pop(index)
        self.assertEqual(ast.dump(changed,include_attributes=False),ast.dump(vars(runtime)['__runtime_source'].method_tree('before_clip'),include_attributes=False))

    def test_actual_parent_build_new_entry_and_unchanged_allocator_resources(self):
        captured=[];original=parent._eight_parent_build
        def capture(args):
            result=original(args)
            if result[0] is not None:captured.append(result[0])
            return result
        with patch.object(parent_fixture,'parent',parent),patch.object(parent,'_eight_parent_build',side_effect=capture), \
                patch.dict(sys.modules,{'native_CURRENT_candidate_audit_provenance_gate_v1':SimpleNamespace(source_gate=lambda manifest:{'source_sha256':{}})}):
            parent_fixture.CPU().generated_build('candidate')
        manifest=captured[0];command=manifest['command'];prefix=command[:command.index('/usr/bin/python3')]
        self.assertEqual(manifest['id'],gate.IDENT)
        self.assertEqual(manifest['resource_request']['ports'],[29851])
        self.assertIn(str(LAB/'adapters/native_CURRENT_outer_MLP_update_v1.py'),json.dumps(manifest))
        self.assertEqual(prefix.count('PYTORCH_ALLOC_CONF='+gate.ALLOCATOR),1)
        self.assertEqual(prefix.count('PYTORCH_CUDA_ALLOC_CONF='+gate.ALLOCATOR),1)
        self.assertEqual(manifest['coordinator_command'][1],parent.__file__)
        with patch.object(parent_fixture,'parent',parent):args=parent_fixture.CPU().args('candidate')
        args.execute=True
        with patch.object(entry.original,'selection',return_value={'changed_runtime_enabled':False}), \
                patch.object(parent,'original_dispatch',side_effect=RuntimeError('ORIGINAL_LONG')),patch.object(parent.c,'load') as load:
            with self.assertRaisesRegex(RuntimeError,'ORIGINAL_LONG'):parent.build(args)
            load.assert_not_called()

    def test_actual_CORE_constructor_contract_no_payload_and_original_fresh(self):
        import torch
        import resum_grpo_training_native_value_v6 as native
        import native_CURRENT_outer_MLP_fresh_restore_worker_v1 as worker
        import launch_native_CURRENT_outer_MLP_fresh_parent_v1 as fresh
        import root_close_native_CURRENT_outer_MLP_cycle_v1 as close
        import root_close_native_CURRENT_outer_MLP_original_fresh_v1 as freshclose
        earned=runtime.earned_gate(runtime.ORIGINAL_GATE)
        values={**earned['spec'],'controlled_arm':'candidate','runtime_manifest':LAB/'CPU_new_outer_manifest.json'}
        for name in ('base','rollouts','provenance','native_current_values','output','resume','resume_compatibility'):
            if values.get(name) is not None:values[name]=Path(values[name])
        manifest={'kind':'native_CURRENT_shared_MLP_stream_controlled_cycle_v1','production_admission':False,
            'campaign_counter_mutations':0,'new_rollouts':0,'comparison_tolerance':None,
            'admission_registry':str(LAB/'experiments'/gate.IDENT/'CPU_fixture_registry.json'),
            'resource_request':{'artifact_root':str(LAB/'experiments'/gate.IDENT)},
            'eight_async_execution':{'CPU_old_eight':True},'outer_MLP_execution':{'CPU_new_outer':True}}
        with patch.object(native,'verify_resume',side_effect=AssertionError('No checkpoint payload hashing')):
            ready=runtime.parent_cpu_ready(SimpleNamespace(**values),manifest,{'maximum_full_segment_tokens':8534},runtime.ORIGINAL_GATE)
        contract=ready['runtime_contract'];profile=contract['controlled_CURRENT_execution']
        self.assertEqual(profile['profile'],gate.PROFILE)
        self.assertEqual(profile['outer_MLP_execution'],manifest['outer_MLP_execution'])
        self.assertEqual(profile['eight_async_execution'],manifest['eight_async_execution'])
        for key,value in gate.EXECUTION_FIELDS.items():self.assertEqual(contract[key],value)
        self.assertIs(worker.current,runtime);self.assertEqual(worker.SOURCE_RECORD,runtime.PACKET)
        self.assertIs(fresh.worker,worker)
        result,dry=fresh.build(SimpleNamespace(id=gate.RESTORE_IDENT,update=None,execute=False))
        self.assertIsNone(result);self.assertFalse(dry['launch_admitted'])
        self.assertEqual(close.IDENTITIES,{gate.IDENT:'candidate'})
        self.assertEqual(freshclose.IDS,{gate.RESTORE_IDENT:'candidate'})
        self.assertIn(29852,fresh._eight_fresh_build.__code__.co_consts)
        self.assertNotIn(29840,fresh._eight_fresh_build.__code__.co_consts)
        self.assertFalse(torch.cuda.is_initialized())

    def test_effective_globals_defaults_reader_delta_and_incomplete_scope_refusal(self):
        import native_CURRENT_outer_MLP_fresh_restore_worker_v1 as worker
        import launch_native_CURRENT_outer_MLP_fresh_parent_v1 as fresh
        import root_close_native_CURRENT_outer_MLP_cycle_v1 as close
        import root_close_native_CURRENT_outer_MLP_original_fresh_v1 as freshclose
        for module in (runtime,parent,reader,worker,fresh,close,freshclose):
            for name,value in vars(module).items():
                if not isinstance(value,FunctionType) or value.__globals__ is not vars(module):continue
                for instruction in dis.get_instructions(value):
                    if instruction.opname=='LOAD_GLOBAL':
                        self.assertTrue(instruction.argval in value.__globals__ or hasattr(__import__('builtins'),instruction.argval),(module.__name__,name,instruction.argval))
        previous=vars(parent)['__outer_parent_source']
        for name in ('main','_eight_parent_build','_previous_build','_execute_v4','_released','cpu_ready'):
            self.assertIs(getattr(parent,name).__globals__,vars(parent))
            self.assertEqual(getattr(parent,name).__defaults__,getattr(previous,name).__defaults__)
        baseline={'numeric':32,**gate.original.DELTA};candidate={**baseline,**gate.EXECUTION_FIELDS}
        self.assertEqual(reader.normalized_contract(candidate),baseline)
        with self.assertRaises(ValueError):reader.normalized_contract({**candidate,'candidate_MLP_checkpoint':'changed'})
        scope={'enabled':True,'closed':True,'all_original_forwards_restored':True,'layers':60,'max_combined':8534,'token_chunk':1024}
        gate.require_outer_scope(scope)
        for key,value in (('closed',False),('layers',59),('max_combined',8768),('all_original_forwards_restored',False)):
            with self.assertRaises(ValueError):gate.require_outer_scope({**scope,key:value})

    def test_preTorch_entry_actual_short_and_wholelong_without_fast_import(self):
        code=r'''
import json,os,sys,tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
sys.path[:0]=[sys.argv[1],sys.argv[2]]
import native_CURRENT_outer_MLP_update_v1 as entry
import native_CURRENT_outer_MLP_gate_v1 as gate
with tempfile.TemporaryDirectory() as directory:
 path=Path(directory)/'manifest.json';path.write_text(json.dumps({'id':gate.IDENT,'controlled_arm':'candidate'}))
 args=SimpleNamespace(execute=True,preflight=False,controlled_arm='candidate',runtime_manifest=path)
 events=[]
 before=gate.before_torch
 def checked_before():before();events.append('beforeTorch')
 fake=SimpleNamespace(run=lambda a,s:events.append('runtime') or {'CPU_fixture':True})
 with patch.object(entry.original,'selection',return_value={'changed_runtime_enabled':True}),patch.object(gate,'before_torch',side_effect=checked_before),patch.object(gate,'source_gate',side_effect=lambda m:events.append('source')),patch.dict(sys.modules,{'native_CURRENT_outer_MLP_runtime_v1':fake}),patch.dict(os.environ,{'PYTORCH_ALLOC_CONF':gate.ALLOCATOR,'PYTORCH_CUDA_ALLOC_CONF':gate.ALLOCATOR}):
  entry.run(args)
 assert events==['beforeTorch','source','runtime'] and 'torch' not in sys.modules
 with patch.object(entry.original,'selection',return_value={'changed_runtime_enabled':False}),patch.object(entry.original,'run',return_value={'original':True}),patch.dict(sys.modules,{'native_CURRENT_outer_MLP_runtime_v1':None,'qat_short_outer_checkpoint_MLP_v2':None}):
  assert entry.run(args)=={'original':True}
print('PASS new preTorch and whole-long dispatch')
'''
        result=subprocess.run(['/usr/bin/python3','-c',code,str(LAB/'adapters'),str(LAB/'orchestration')],
            capture_output=True,text=True,env={**os.environ,'CUDA_VISIBLE_DEVICES':'','PYTHONDONTWRITEBYTECODE':'1'},timeout=30)
        self.assertEqual(result.returncode,0,result.stderr)


if __name__=='__main__':unittest.main()
