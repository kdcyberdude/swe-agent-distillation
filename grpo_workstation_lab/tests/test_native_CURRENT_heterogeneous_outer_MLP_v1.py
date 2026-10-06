"""New selector/identity/predecessor/namespace seams; no actual GPU or payload reads."""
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
import native_CURRENT_heterogeneous_outer_MLP_gate_v1 as gate
import native_CURRENT_heterogeneous_outer_MLP_runtime_v1 as runtime
import native_CURRENT_heterogeneous_outer_MLP_update_v1 as entry
import launch_native_CURRENT_heterogeneous_outer_MLP_parent_v1 as parent
import root_verify_actual_native_CURRENT_heterogeneous_outer_MLP_cycle_v1 as reader
import test_native_CURRENT_shared_MLP_stream_parent_v1 as parent_fixture
import gemma_V8_heterogeneous_stable_streams_v1 as selector

SELECTOR_REVIEW={'path':str(LAB/'reports/gemma_V8_heterogeneous_stable_streams_v1_independent_source_review.json'),
    'sha256':'fc6c7eab3e35a7d7cbaca67527ee6c358a64d297907d4a4343131171df417d48'}

class CPU(unittest.TestCase):
    def test_actual_component_selector_proofs_and_predecessor_required(self):
        qualification,pins=gate.selector_evidence(SELECTOR_REVIEW)
        self.assertTrue(qualification['both_actual_eight_and_thirtytwo_stream_components_qualified'])
        self.assertTrue(pins)
        with self.assertRaises(FileNotFoundError):gate.predecessor_evidence({'path':str(LAB/'CPU_unearned_predecessor.json'),'sha256':'0'*64})
        with patch.object(vars(gate)['__gate_source'],'source_gate',return_value={'source_sha256':{}}),self.assertRaises((KeyError,ValueError)):
            gate.source_gate({'heterogeneous_execution':{'profile':gate.PROFILE}})

    def test_complete_predecessor_schema_only_fixture_and_state_negative(self):
        # Existing closed eight report supplies real field/schema values only.
        # This patched-memory fixture is explicitly NOT a future qualified proof.
        base=json.loads((LAB/'reports/ROOT_actual_native_CURRENT_eight_async_cycle_qualification_v1.json').read_text())
        proof=copy.deepcopy(base);proof.update(kind='ROOT_actual_native_CURRENT_outer_MLP_cycle_qualification_v1',
            reader_source=gate.PREDECESSOR_READER,candidate_outer_MLP_execution={'source_packet':gate.PREDECESSOR_PACKET})
        references={key:{'path':'CPU_'+key,'sha256':'0'*64} for key in ('arm_complete','update_closure','fresh_closure','manifest')}
        proof['inputs']['candidate']['arm_complete']=references['arm_complete']
        complete={'status':'pass','all_GPU_phases_complete':True,'update_closure':references['update_closure'],'fresh_closure':references['fresh_closure']}
        update={'status':'pass','manifest':references['manifest'],'ended_lease':{'ended':True}}
        fresh={'status':'pass','ended_lease':{'ended':True}}
        manifest={'id':vars(gate)['__gate_source'].IDENT,'outer_MLP_execution':proof['candidate_outer_MLP_execution']}
        ref={'path':str(LAB/'CPU_future_qualifier.json'),'sha256':'0'*64}
        # Local link paths stay valid within the source gate's path namespace.
        for link in references.values():link['path']=str(LAB/link['path'])
        values={ref['path']:proof,references['arm_complete']['path']:complete,references['update_closure']['path']:update,
            references['fresh_closure']['path']:fresh,references['manifest']['path']:manifest}
        with patch.object(gate,'checked',side_effect=lambda link:values[link['path']]):
            self.assertTrue(gate.predecessor_evidence(ref))
            for change in ('raw','state','owner'):
                bad=copy.deepcopy(proof)
                if change=='raw':bad['global_gradient_elements']=1
                if change=='state':bad['all6_actual_postStep_AdamW_RNG_state']['0']['optimizer']['state_tensor_scalar_bytes_exact']=False
                if change=='owner':bad['candidate_outer_MLP_execution']['source_packet']={'path':'wrong','sha256':'0'*64}
                values[ref['path']]=bad
                with self.assertRaises(ValueError):gate.predecessor_evidence(ref)

    def test_real_admission_identity_arguments_using_saved_original_schema(self):
        import torch
        import qat_full_update as identities
        path=LAB/'experiments/RESUMNATIVEK6UPDATECURRENTEIGHTASYNC1/manifest.json'
        manifest=json.loads(path.read_text());artifact=path.parent
        saved=json.loads((artifact/'parent_admission_v1.json').read_text())
        self.assertNotIn('all_selected_GPUs_released_before_launch',saved)
        admission={**saved,'all_selected_GPUs_released_before_launch':True}
        inventory=json.loads((LAB/'inventory/hardware.json').read_text())
        original_read=Path.read_text
        obj=runtime.CurrentRuntime.__new__(runtime.CurrentRuntime);obj.manifest=manifest
        obj.args=SimpleNamespace(runtime_manifest=path)
        def read(value,*args,**kwargs):
            return json.dumps(admission) if value==artifact/'parent_admission_v1.json' else original_read(value,*args,**kwargs)
        for rank in range(6):
            hardware=inventory['gpus'][rank]
            namespace={'device':torch.device,'cuda':SimpleNamespace(get_device_properties=lambda device:SimpleNamespace(name=hardware['name']))}
            obj.namespace={'torch':SimpleNamespace(**namespace),'dist':SimpleNamespace(get_rank=lambda:rank),
                '_GROUP':{'rollouts':[SimpleNamespace(segments=[SimpleNamespace(input_ids=(0,)*2),SimpleNamespace(input_ids=(0,)*8534)])]}}
            def actual_assert(index):
                self.assertEqual(index,rank)
                bus=hardware['pci_bus_id'].lower()
                return identities.assert_rank_identity(index,bus,hardware['uuid'],inventory)
            with patch.object(Path,'read_text',read),patch.object(identities,'verify_rank_device_identity',side_effect=actual_assert):
                kwargs=obj.attention_admission(torch.device('cuda',rank))
            self.assertEqual(selector.selected_stream_count(kwargs['manifest'],kwargs['admission'],kwargs['admitted_identity']),32 if rank in (0,1,5) else 8)
            self.assertEqual(kwargs['admitted_identity']['pci_bus_id'],selector.BUSES[rank])
            self.assertEqual(kwargs['maximum_sequence_length'],8534)
            wrong={**kwargs['admitted_identity'],'GPU_uuid':selector.UUIDS[(rank+1)%6]}
            with self.assertRaises(RuntimeError):selector.selected_stream_count(manifest,admission,wrong)
        self.assertFalse(torch.cuda.is_initialized())

    def test_effective_24_round_admitted_selector_and_unchanged_outer_scope(self):
        import torch
        import qat_short_outer_checkpoint_MLP_v2 as outer
        import test_qat_short_outer_checkpoint_MLP_v1 as fixture
        with patch.object(fixture,'candidate',outer):policy=fixture.Fixture().policy
        events=[];calls=[]
        @contextmanager
        def attention(*args,**kwargs):
            self.assertEqual(kwargs['maximum_sequence_length'],8534)
            self.assertEqual(kwargs['admitted_identity']['physical_index'],0)
            events.append('selector_enter');state={'all61_original_configs_restored':False}
            try:yield state
            finally:state['all61_original_configs_restored']=True;events.append('selector_fenced')
        @contextmanager
        def cached(*args):
            events.append('cache_enter')
            try:yield
            finally:events.append('cache_exit')
        @contextmanager
        def observed(*args):
            self.assertTrue(all(layer.mlp.forward.__func__ is outer._CHUNK_FORWARD for layer in policy.text_model.layers))
            yield {'prepared_buffers':list(range(240))}
        obj=runtime.CurrentRuntime.__new__(runtime.CurrentRuntime)
        obj.initial={};obj.closed=False;obj.loop=None;obj.rounds=0;obj.selected=[];obj.storage=object()
        obj.args=SimpleNamespace(controlled_arm='candidate');obj.manifest={};obj.observer=SimpleNamespace(scope=observed)
        obj.namespace={'_GROUP':{'rollouts':[SimpleNamespace(segments=[SimpleNamespace(input_ids=(0,)*8534) for _ in range(140)])]},
            'old':SimpleNamespace(resum=SimpleNamespace(selected_logprobs=lambda *a:None))}
        def backward(*args):
            calls.append(1);obj.selected.append({})
            self.assertTrue(all(layer.mlp.forward.__func__ is outer._CHUNK_FORWARD for layer in policy.text_model.layers))
        obj._backward=backward;obj.require_ready_unchanged=lambda:events.append('ready_checked')
        obj.attention_admission=lambda device:{'maximum_sequence_length':8534,'manifest':{},'admission':{},'admitted_identity':{'physical_index':0}}
        with patch.object(selector,'attention_scope',attention),patch.object(selector,'require_closed',side_effect=lambda:events.append('closed_guard')), \
                patch.object(gate,'source_gate',return_value={}),patch.dict(sys.modules,{'qat_bf16_recomputed_policy_v25_shared_host_mlp_cache_v1':SimpleNamespace(backward_scope=cached,clear_before_step=lambda storage:events.append('cache_empty'))}):
            for index in range(24):obj.backward(policy,None,None,0.,'CPU_fixture')
            obj.close_backward()
        self.assertEqual(len(calls),24);self.assertEqual(events.count('selector_enter'),1)
        self.assertTrue(obj.outer_mlp_state['closed'] and obj.outer_mlp_state['all_original_forwards_restored'])
        self.assertTrue(all('forward' not in vars(layer.mlp) for layer in policy.text_model.layers))
        self.assertLess(events.index('selector_fenced'),events.index('cache_empty'));self.assertFalse(torch.cuda.is_initialized())

    def test_exact_inverse_backwardscope_preclip_and_one_admission_field(self):
        previous=vars(runtime)['__runtime_source'];changed=copy.deepcopy(runtime._heterogeneous_backward_tree)
        for node in ast.walk(changed):
            if isinstance(node,ast.Import):
                for alias in node.names:
                    if alias.name=='gemma_V8_heterogeneous_stable_streams_v1':alias.name='BASE_shared_host_MLP_eight_stream_attention_caller_v1'
            elif isinstance(node,ast.Call) and ast.unparse(node.func)=='streams.attention_scope':node.keywords=[item for item in node.keywords if item.arg is not None]
        self.assertEqual(ast.dump(changed,include_attributes=False),ast.dump(previous._backward_tree,include_attributes=False))
        changed=copy.deepcopy(parent._heterogeneous_execution)
        for node in ast.walk(changed):
            if isinstance(node,ast.Dict):
                for index in reversed(range(len(node.keys))):
                    if isinstance(node.keys[index],ast.Constant) and node.keys[index].value=='all_selected_GPUs_released_before_launch':
                        node.keys.pop(index);node.values.pop(index)
        self.assertEqual(ast.dump(changed,include_attributes=False),ast.dump(vars(parent)['__heterogeneous_parent_source']._execution,include_attributes=False))
        changed=copy.deepcopy(runtime._heterogeneous_before_tree)
        for node in ast.walk(changed):
            if isinstance(node,ast.Constant) and node.value=='actual_heterogeneous_stream_scope':node.value='actual_eight_stream_scope'
            elif isinstance(node,ast.Dict):
                for index in reversed(range(len(node.keys))):
                    if isinstance(node.keys[index],ast.Constant) and node.keys[index].value=='actual_heterogeneous_GPU_identity':node.keys.pop(index);node.values.pop(index)
        self.assertEqual(ast.dump(changed,include_attributes=False),ast.dump(previous._before_tree,include_attributes=False))

    def test_generated_parent_new_protocol_long_fallback_and_exact_execution_allowlist(self):
        capture=[];original=parent._eight_parent_build
        def build(args):
            result=original(args)
            if result[0] is not None:capture.append(result[0])
            return result
        with patch.object(parent_fixture,'parent',parent),patch.object(parent,'_eight_parent_build',side_effect=build), \
                patch.dict(sys.modules,{'native_CURRENT_candidate_audit_provenance_gate_v1':SimpleNamespace(source_gate=lambda manifest:{'source_sha256':{}})}):
            parent_fixture.CPU().generated_build('candidate')
        manifest=capture[0];self.assertEqual(manifest['id'],gate.IDENT)
        self.assertIn(str(LAB/'adapters/native_CURRENT_heterogeneous_outer_MLP_update_v1.py'),json.dumps(manifest))
        self.assertEqual(manifest['resource_request']['ports'],[29853]);self.assertEqual(manifest['coordinator_command'][1],parent.__file__)
        with patch.object(parent_fixture,'parent',parent):args=parent_fixture.CPU().args('candidate')
        args.execute=True
        with patch.object(entry.original,'selection',return_value={'changed_runtime_enabled':False}),patch.object(parent,'original_dispatch',side_effect=RuntimeError('WHOLE_ORIGINAL')),patch.object(parent.c,'load') as load:
            with self.assertRaisesRegex(RuntimeError,'WHOLE_ORIGINAL'):parent.build(args)
            load.assert_not_called()
        baseline={'numeric':32,**gate.original.DELTA};candidate={**baseline,**gate.EXECUTION_FIELDS}
        self.assertEqual(reader.normalized_contract(candidate),baseline)
        with self.assertRaises(ValueError):reader.normalized_contract({**candidate,'candidate_backward_attention':'all32'})

    def test_original_fresh_constructor_globals_defaults_and_selected_scope_negatives(self):
        import torch
        import native_CURRENT_heterogeneous_outer_MLP_fresh_restore_worker_v1 as worker
        import launch_native_CURRENT_heterogeneous_outer_MLP_fresh_parent_v1 as fresh
        import root_close_native_CURRENT_heterogeneous_outer_MLP_cycle_v1 as close
        import root_close_native_CURRENT_heterogeneous_outer_MLP_original_fresh_v1 as freshclose
        self.assertIs(worker.current,runtime);self.assertEqual(worker.SOURCE_RECORD,runtime.PACKET)
        self.assertIs(fresh.worker,worker)
        result,ready=fresh.build(SimpleNamespace(id=gate.RESTORE_IDENT,update=None,execute=False))
        self.assertIsNone(result);self.assertFalse(ready['launch_admitted']);self.assertIn(29854,fresh._eight_fresh_build.__code__.co_consts)
        self.assertEqual(close.IDENTITIES,{gate.IDENT:'candidate'});self.assertEqual(freshclose.IDS,{gate.RESTORE_IDENT:'candidate'})
        for module in (runtime,parent,reader,worker,fresh,close,freshclose):
            for name,value in vars(module).items():
                if not isinstance(value,FunctionType) or value.__globals__ is not vars(module):continue
                for ins in dis.get_instructions(value):
                    if ins.opname=='LOAD_GLOBAL':self.assertTrue(ins.argval in value.__globals__ or hasattr(__import__('builtins'),ins.argval),(module.__name__,name,ins.argval))
        for rank in (0,2):
            count=32 if rank==0 else 8
            identity={'rank':rank,'physical_index':rank,'GPU_uuid':selector.UUIDS[rank],'GPU_name':'NVIDIA GeForce RTX '+('5090' if rank==0 else '4090'),'pci_bus_id':selector.BUSES[rank],'manifest_sha256':'0'*64}
            stats={'closed':True,'state_cleared':True,'all_streams_fenced':True,'fenced_streams':[True]*count,'stream_handles':list(range(count)),
                'eligible_forwards':2,'eligible_backwards':1,'inner_calls':72,'drained_calls':72,'max_pending_calls':count,'fallback_forwards':0,'fallback_lengths':{}}
            row={'rank':rank,'manifest_sha256':'0'*64,'actual_heterogeneous_GPU_identity':identity,'actual_heterogeneous_stream_scope':{'enabled':True,'all61_original_configs_restored':True,'physical_index':rank,'selected_stream_count':count,'selected_backend':selector.BACKENDS[count],'scope_statistics':stats},
                'scope_closed_before_inspection':True,'candidate_optimizer_steps_at_comparison':0,'actual_eight_async_allocator':{'backend':'cudaMallocAsync','import_environment':{'PYTORCH_ALLOC_CONF':gate.ALLOCATOR,'PYTORCH_CUDA_ALLOC_CONF':gate.ALLOCATOR}},
                'actual_outer_MLP_scope':{'enabled':True,'closed':True,'all_original_forwards_restored':True,'layers':60,'max_combined':8534,'token_chunk':1024}}
            gate.require_scope(row)
            for field,value in (('fenced_streams',[True]*(count-1)),('max_pending_calls',count//2),('fallback_forwards',1)):
                bad=copy.deepcopy(row);bad['actual_heterogeneous_stream_scope']['scope_statistics'][field]=value
                with self.assertRaises(ValueError):gate.require_scope(bad)
        self.assertFalse(torch.cuda.is_initialized())

if __name__=='__main__':unittest.main()
