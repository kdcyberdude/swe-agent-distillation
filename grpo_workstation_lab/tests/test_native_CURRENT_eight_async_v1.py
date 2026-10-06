"""Exact CPU construction/proof-boundary checks; no payload reads or live operations."""
import ast
import copy
import dis
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import FunctionType, SimpleNamespace
import unittest
from unittest.mock import patch

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB / 'adapters'), str(LAB / 'orchestration')]
import native_CURRENT_eight_async_gate_v1 as gate
import native_CURRENT_eight_async_runtime_v1 as runtime
import native_CURRENT_eight_async_update_v1 as entry
import launch_native_CURRENT_eight_async_parent_v1 as parent
import root_verify_actual_native_CURRENT_eight_async_cycle_v1 as reader
import grpo_workstation_lab.tests.test_native_CURRENT_shared_MLP_stream_parent_v1 as parent_fixture


class CPU(unittest.TestCase):
    def test_actual_component_typed_gate_and_future_review_required(self):
        evidence = gate.component_evidence()
        self.assertTrue(evidence['both_actual_eight_stream_components_qualified'])
        self.assertFalse(evidence['whole_model_qualified'])
        with self.assertRaises((KeyError, ValueError, FileNotFoundError)):
            gate.source_gate({'eight_async_execution': {'profile': gate.PROFILE}})

    def test_defaults_globals_and_transitive_parent_bindings(self):
        for name in ('_v2_build','_previous_build','_outer_build','_current_build','_outer_execute',
                '_execute_v4','_released','main','_original_cpu_ready','_eight_parent_build'):
            function = getattr(parent, name)
            self.assertIs(function.__globals__, vars(parent), name)
            self.assertEqual(function.__defaults__, getattr(vars(parent)['__eight_parent_source'], name, function).__defaults__)
        self.assertIsNot(parent._previous_build, parent._eight_parent_build)
        for module in (runtime, parent, reader):
            for name, value in vars(module).items():
                if not isinstance(value, FunctionType) or value.__globals__ is not vars(module): continue
                for ins in dis.get_instructions(value):
                    if ins.opname == 'LOAD_GLOBAL':
                        self.assertTrue(ins.argval in value.__globals__ or hasattr(__import__('builtins'), ins.argval), (name,ins.argval))

    def test_generated_working_parent_build_new_entry_both_aliases_unchanged_budgets(self):
        captured = []
        original = parent._eight_parent_build
        def capture(args):
            result = original(args)
            if result[0] is not None: captured.append(result[0])
            return result
        sidecar = SimpleNamespace(source_gate=lambda manifest: {'source_sha256': {}})
        with patch.object(parent_fixture, 'parent', parent), patch.object(parent, '_eight_parent_build', side_effect=capture), \
                patch.dict(sys.modules, {'native_CURRENT_candidate_audit_provenance_gate_v1': sidecar}):
            parent_fixture.CPU().generated_build('candidate')
        manifest = captured[0]; command = manifest['command']; before = command[:command.index('/usr/bin/python3')]
        self.assertEqual(before.count('PYTORCH_CUDA_ALLOC_CONF=' + gate.ALLOCATOR), 1)
        self.assertEqual(before.count('PYTORCH_ALLOC_CONF=' + gate.ALLOCATOR), 1)
        self.assertIn(str(LAB / 'adapters/native_CURRENT_eight_async_update_v1.py'), json.dumps(manifest))
        self.assertEqual(manifest['shared_gpu_builder_command'][1], parent.__file__)
        self.assertEqual(manifest['coordinator_command'][1], parent.__file__)
        self.assertEqual(manifest['id'], gate.IDENT)
        self.assertEqual(manifest['resource_request']['per_gpu_peak_vram_gib_estimate_by_index'], [27,27,23,23,23,27])
        self.assertEqual(manifest['resource_request']['per_gpu_reserve_gib'], .4)

    def test_real_main_execute_protocol_and_long_dispatch_before_recipe(self):
        args = parent_fixture.CPU().args('candidate')
        with patch.object(parent_fixture, 'parent', parent): args = parent_fixture.CPU().args('candidate')
        args.execute = True
        with patch.object(entry.original, 'selection', return_value={'changed_runtime_enabled': False}), \
                patch.object(parent, 'original_dispatch', side_effect=RuntimeError('ORIGINAL_LONG')), \
                patch.object(parent.c, 'load') as load:
            with self.assertRaisesRegex(RuntimeError, 'ORIGINAL_LONG'): parent.build(args)
            load.assert_not_called()
        manifest = {'id': gate.IDENT}; events = []
        with patch.object(sys, 'argv', [parent.__file__, '--id', gate.IDENT, '--controlled-arm', 'candidate', '--execute', '--parent-packet-sha', '0'*64]), \
                patch.object(parent, 'build', side_effect=lambda args: (events.append('build') or manifest, {})), \
                patch.object(parent, 'execute', side_effect=lambda m,r: events.append('execute') or {'CPU_fixture': True}), \
                patch.object(parent.c, 'load', return_value={'CPU_checks_status':'pass','CUDA_initialized':False,'source_sha256':{}}), patch.object(parent.c, 'checked', return_value={'CPU_checks_status':'pass','CUDA_initialized':False,'source_sha256':{}}), \
                patch.object(parent.p, 'sha', return_value='0'*64), patch.object(parent.c, 'verify_pins'):
            parent.main()
        self.assertEqual(events, ['build','execute'])

    def test_runtime_methods_inverse_AST_exact_original(self):
        for name in ('backward','close_backward','before_clip'):
            changed = runtime.method_tree(name)
            for node in ast.walk(changed):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name == 'BASE_shared_host_MLP_eight_stream_attention_caller_v1':
                            alias.name = 'BASE_shared_host_MLP_stream_attention_caller_v1'
                elif isinstance(node, ast.Call) and ast.unparse(node) == 'gate.source_gate(self.manifest)':
                    node.func = ast.Attribute(ast.Name('common',ast.Load()),'stream_runtime_gates',ast.Load())
                elif isinstance(node, ast.Constant) and node.value == 'actual_eight_stream_scope': node.value = 'actual_four_stream_scope'
                elif isinstance(node, ast.Dict):
                    for index in reversed(range(len(node.keys))):
                        key = node.keys[index]
                        if isinstance(key, ast.Constant) and key.value == 'actual_eight_async_allocator':
                            node.keys.pop(index);node.values.pop(index)
            original = ast.parse(__import__('textwrap').dedent(inspect.getsource(getattr(runtime.original.CurrentRuntime,name))))
            self.assertEqual(ast.dump(changed,include_attributes=False),ast.dump(original,include_attributes=False))

    def test_contract_allowlist_numeric_change_rejected_and_scope_eight(self):
        baseline = {'loss_precision':'original','numeric':32,**gate.original.DELTA}
        candidate = {**baseline,**gate.EXECUTION_FIELDS}
        self.assertEqual(reader.normalized_contract(candidate),baseline)
        changed = {**candidate,'numeric':64}
        self.assertNotEqual(reader.normalized_contract(changed),baseline)
        with self.assertRaises(ValueError): reader.normalized_contract({**candidate,'candidate_allocator_backend':'native'})
        stats = {'closed':True,'state_cleared':True,'all_streams_fenced':True,'fenced_streams':[True]*8,
            'stream_handles':list(range(8)),'eligible_forwards':2,'eligible_backwards':2,'inner_calls':8,'drained_calls':8,
            'max_pending_calls':8,'fallback_forwards':0,'fallback_lengths':{}}
        row = {'actual_eight_stream_scope': {'enabled':True,'all61_original_configs_restored':True,'scope_statistics':stats},
            'scope_closed_before_inspection':True,'candidate_optimizer_steps_at_comparison':0,
            'actual_eight_async_allocator':{'backend':'cudaMallocAsync','import_environment':{'PYTORCH_ALLOC_CONF':gate.ALLOCATOR,'PYTORCH_CUDA_ALLOC_CONF':gate.ALLOCATOR}}}
        gate.require_scope(row)
        for field,value in (('fenced_streams',[True]*4),('max_pending_calls',9),('fallback_forwards',1)):
            bad=copy.deepcopy(row);bad['actual_eight_stream_scope']['scope_statistics'][field]=value
            with self.assertRaises(ValueError):gate.require_scope(bad)

    def test_entry_fresh_preTorch_and_long_default_without_fast_import(self):
        code = r"""
import json,sys,tempfile,os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
sys.path[:0]=[sys.argv[1],sys.argv[2]]
import native_CURRENT_eight_async_update_v1 as entry
with tempfile.TemporaryDirectory() as d:
 path=Path(d)/'manifest.json';path.write_text(json.dumps({'id':'RESUMNATIVEK6UPDATECURRENTEIGHTASYNC1','controlled_arm':'candidate'}))
 args=SimpleNamespace(execute=True,preflight=False,controlled_arm='candidate',runtime_manifest=path)
 events=[]
 import native_CURRENT_eight_async_gate_v1 as gate
 original=gate.before_torch
 def before(): original();events.append('beforeTorch')
 fake=SimpleNamespace(run=lambda a,s: events.append('runtime') or {'pass':True})
 with patch.object(entry.original,'selection',return_value={'changed_runtime_enabled':True}),patch.object(gate,'before_torch',side_effect=before),patch.object(gate,'source_gate',side_effect=lambda m:events.append('gate')),patch.dict(sys.modules,{'native_CURRENT_eight_async_runtime_v1':fake}),patch.dict(os.environ,{'PYTORCH_ALLOC_CONF':gate.ALLOCATOR,'PYTORCH_CUDA_ALLOC_CONF':gate.ALLOCATOR}):
  entry.run(args)
 assert events==['beforeTorch','gate','runtime'] and 'torch' not in sys.modules
 with patch.object(entry.original,'selection',return_value={'changed_runtime_enabled':False}),patch.object(entry.original,'run',return_value={'original':True}),patch.dict(sys.modules,{'native_CURRENT_eight_async_runtime_v1':None}):
  assert entry.run(args)=={'original':True}
print('PASS noTorch entry and long dispatch')
"""
        result=subprocess.run(['/usr/bin/python3','-c',code,str(LAB/'adapters'),str(LAB/'orchestration')],capture_output=True,text=True,
            env={**os.environ,'CUDA_VISIBLE_DEVICES':'','PYTHONDONTWRITEBYTECODE':'1'},timeout=30)
        self.assertEqual(result.returncode,0,result.stderr)

    def test_actual_CORE_constructor_and_parent_CPU_ready_from_earned_metadata_only(self):
        import resum_grpo_training_native_value_v6 as original
        import torch
        self.assertFalse(torch.cuda.is_initialized())
        earned = runtime.earned_gate(runtime.ORIGINAL_GATE)
        values = {**earned['spec'], 'controlled_arm':'candidate', 'runtime_manifest':LAB/'CPU_fixture_newmanifest.json'}
        for name in ('base','rollouts','provenance','native_current_values','output','resume','resume_compatibility'):
            if values.get(name) is not None: values[name] = Path(values[name])
        request=SimpleNamespace(**values)
        descriptor={'CPU_fixture':'future_actual_review_still_required'}
        manifest={'kind':'native_CURRENT_shared_MLP_stream_controlled_cycle_v1','production_admission':False,
            'campaign_counter_mutations':0,'new_rollouts':0,'comparison_tolerance':None,
            'admission_registry':str(LAB/'experiments'/gate.IDENT/'CPU_fixture_registry.json'),
            'resource_request':{'artifact_root':str(LAB/'experiments'/gate.IDENT)},'eight_async_execution':descriptor}
        with patch.object(original,'verify_resume',side_effect=AssertionError('No payload hashing permitted in earned CPU metadata fixture')):
            ready=runtime.parent_cpu_ready(request,manifest,{'maximum_full_segment_tokens':8534},runtime.ORIGINAL_GATE)
        contract=ready['runtime_contract']
        self.assertEqual(contract['controlled_CURRENT_execution']['eight_async_execution'],descriptor)
        self.assertEqual(contract['controlled_CURRENT_execution']['profile'],gate.PROFILE)
        for key,value in gate.EXECUTION_FIELDS.items():self.assertEqual(contract[key],value)
        self.assertEqual(ready['original_resume_compatibility_payload']['successor_source_packet']['path'],str(runtime.original.PACKET))
        self.assertFalse(torch.cuda.is_initialized())

    def test_original_factory_fresh_construction_and_alias_defaults(self):
        import torch
        self.assertFalse(torch.cuda.is_initialized())
        import native_CURRENT_eight_async_fresh_restore_worker_v1 as worker
        import launch_native_CURRENT_eight_async_fresh_parent_v1 as fresh
        import root_close_native_CURRENT_eight_async_cycle_v1 as close
        import root_close_native_CURRENT_eight_async_original_fresh_v1 as freshclose
        self.assertIs(worker.current,runtime);self.assertEqual(worker.RESTORE_PACKET,gate.PACKET)
        self.assertEqual(worker.SOURCE_RECORD,runtime.original.PACKET)
        self.assertIs(fresh.worker,worker);self.assertIs(fresh.current,runtime)
        for module in (worker,fresh,close,freshclose):
            for name,function in vars(module).items():
                if not isinstance(function,FunctionType) or function.__globals__ is not vars(module): continue
                for ins in dis.get_instructions(function):
                    if ins.opname=='LOAD_GLOBAL':self.assertTrue(ins.argval in function.__globals__ or hasattr(__import__('builtins'),ins.argval),(module.__name__,name,ins.argval))
        result,ready=fresh.build(SimpleNamespace(id=gate.RESTORE_IDENT,update=None,execute=False))
        self.assertIsNone(result);self.assertFalse(ready['launch_admitted'])
        self.assertEqual(close.IDENTITIES,{gate.IDENT:'candidate'})
        self.assertEqual(freshclose.IDS,{gate.RESTORE_IDENT:'candidate'})
        self.assertFalse(torch.cuda.is_initialized())


if __name__=='__main__':unittest.main()
