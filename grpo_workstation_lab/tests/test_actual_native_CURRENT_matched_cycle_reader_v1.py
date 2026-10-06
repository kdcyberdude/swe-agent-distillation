"""Focused synthetic CPU reader fixtures; never read actual training payloads."""
import copy
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

LAB=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(LAB/'orchestration'))
import root_verify_actual_native_CURRENT_shared_MLP_stream_cycle_v1 as reader


class CPU(unittest.TestCase):
    def test_complete_half_result_requires_all_six_raw_before_clip_receipts(self):
        source={'immutable_numeric_CORE':'fixture'}; declaration={'explicit':'nonnumeric_glue'}
        sidecar_key='grpo_workstation_lab/adapters/native_CURRENT_candidate_audit_provenance_gate_v1.py'
        runtime={**reader.COMMON,'controlled_CURRENT_execution':{'arm':'baseline','source_packet':reader.PACKET}}
        baseline={'owner':{'invocation_id':'B','unit':'B.service'},'manifest':{'runtime_contract':runtime},
            'metadata':{'source_sha256':source,'contract':{'CORE':'same'},'adapter_sha256':'same','applied_prepared_sha256':['same']},
            'closure':{'kind':'ROOT_actual_CURRENT_update_natural_terminal_v1','status':'pass'},
            'checkpoint':'/CPU_fixture/B','timing':{'elapsed_seconds':100},'preclips':{},
            'restores':{key:{'optimizer_state':'already independently checked'} for key in reader.RANKS}}
        candidate=copy.deepcopy(baseline);candidate['owner']={'invocation_id':'C','unit':'C.service'}
        candidate['checkpoint']='/CPU_fixture/C';candidate['timing']={'elapsed_seconds':49}
        candidate['manifest'].update(metadata_sidecar_provenance=declaration,source_sha256={sidecar_key:'0'*64},
            original_CURRENT_baseline_closure={'path':'/CPU_fixture/B_closed.json','sha256':'0'*64})
        candidate['manifest']['runtime_contract']['controlled_CURRENT_execution'].update(arm='candidate',metadata_gate=declaration)
        before={'losses':[1.],'grad_norm':1.,'rounds':24,'real_segments':24,'initial_state':{'restored':4},
            'prepared_buffers':['all240'],'selected_outputs':['all24'],'parity':{'actual':'already independently checked'},
            'diagnostic_gradients':{'actual':'CPU_bytes'}}
        exact={'scope':'named_unclipped_gradients_no_new_tolerance','all_six_ranks_exact_equal':True,
            'all6_original_objective_forward_packed_state_exact':True,'comparison_tolerance':None,
            'global_unequal_elements':0,'global_max_abs_difference':0,'global_relative_l2_difference':0,
            'global_elements':6,'local_named_gradients':[{'exact_equal':True,'unequal_elements':0,'max_abs_difference':0}]}
        for key in reader.RANKS:
            baseline['preclips'][key]=copy.deepcopy(before)
            candidate['preclips'][key]={**copy.deepcopy(before),'comparison_before_clip':copy.deepcopy(exact)}
        def checked(ref):
            if ref==reader.PACKET:return {'source_sha256':{**source,'grpo_workstation_lab/adapters/k6_restore_only_v1.py':'0'*64}}
            return {**baseline['closure'],'kind':'ROOT_actual_CURRENT_baseline_before_candidate_v1'}
        glue=SimpleNamespace(source_gate=lambda manifest:{'metadata_gate':declaration,'source_sha256':{sidecar_key:'0'*64}},audit_bundle=None)
        inputs={'kind':'ROOT_actual_CURRENT_matched_cycle_closed_inputs_v1','source_packet':reader.PACKET,
            'qualification_claimed':False,'baseline':{},'candidate':{}}
        with patch.object(reader,'checked',side_effect=checked),patch.object(reader,'sha',return_value='0'*64), \
                patch.object(reader,'load_arm',side_effect=lambda spec,arm,packet:baseline if arm=='baseline' else candidate), \
                patch.object(reader,'require_parity_pair'),patch.object(reader,'compare_saved_state',return_value={'exact':True}), \
                patch.object(reader,'compare_gradients',return_value={'local_elements':1,'local_nonzero':True}), \
                patch.dict(sys.modules,{'native_CURRENT_candidate_audit_provenance_gate_v1':glue}):
            result=reader.verify(inputs)
            self.assertTrue(result['controlled_CURRENT_cycle_half_elapsed_verified'])
            self.assertEqual(result['global_gradient_elements'],6)
            self.assertFalse(result['changed_profile32768_qualified'])
            candidate['timing']['elapsed_seconds']=51
            self.assertFalse(reader.verify(inputs)['controlled_CURRENT_cycle_half_elapsed_verified'])
            candidate['preclips']['5']['comparison_before_clip']['all_six_ranks_exact_equal']=False
            with self.assertRaisesRegex(ValueError,'before-clip raw comparator'):reader.verify(inputs)

    def test_full_controller_wall_charge_no_invented_monotonic_start(self):
        result=reader.elapsed({'start_UTC':'2026-10-05T14:10:01.590608+00:00'},
            {'end_UTC':'2026-10-05T15:10:01.590608+00:00'},[])
        self.assertEqual(result['elapsed_seconds'],3600)
        self.assertIsNone(result['controller_start_monotonic_ns'])
        self.assertFalse(result['clock_offset_drift_checked'])
        self.assertFalse(result['full_phase_clock_offset_drift_checked'])
        captured={'UTC':'2026-10-05T14:10:01.590608+00:00',
            'time_ns':int(datetime.fromisoformat('2026-10-05T14:10:01.590608+00:00').timestamp()*10**9),
            'monotonic_ns':123000000000}
        candidate=reader.elapsed({'start_UTC':captured['UTC'],'phase_start_clock_anchor':captured},
            {'end_UTC':'2026-10-05T15:10:01.590608+00:00'},[])
        self.assertEqual(candidate['controller_start_monotonic_ns'],captured['monotonic_ns'])

    def test_actual_clock_offset_shift_refused(self):
        wall=int(datetime(2026,10,5,tzinfo=timezone.utc).timestamp())*10**9
        anchors=[{'UTC':'2026-10-05T00:00:00+00:00','time_ns':wall,'monotonic_ns':1_000_000_000},
            {'UTC':'2026-10-05T00:00:10+00:00','time_ns':wall+10_000_000_000,'monotonic_ns':11_000_000_000}]
        request={'start_UTC':anchors[0]['UTC']}; fresh={'end_UTC':anchors[1]['UTC']}
        self.assertTrue(reader.elapsed(request,fresh,anchors)['clock_offset_drift_checked'])
        anchors[1]['monotonic_ns']-=2_000_000_000
        with self.assertRaisesRegex(ValueError,'offset changed'): reader.elapsed(request,fresh,anchors)

    def scope(self):
        return {'scope_closed_before_inspection':True,'candidate_optimizer_steps_at_comparison':0,
            'actual_four_stream_scope':{'enabled':True,'all61_original_configs_restored':True,
                'scope_statistics':{'closed':True,'state_cleared':True,'all_streams_fenced':True,
                    'fenced_streams':[True]*4,'stream_handles':[11,12,13,14],
                    'eligible_forwards':24,'eligible_backwards':24,'inner_calls':100,'drained_calls':100,
                    'max_pending_calls':4,'fallback_forwards':0,'fallback_lengths':{}}}}

    def test_scope_requires_every_original_drain_fence_and_restore(self):
        reader.require_scope(self.scope())
        for key,value in (('drained_calls',99),('max_pending_calls',5),('stream_handles',[11]*4),('fenced_streams',[True]*3+[False])):
            row=self.scope();row['actual_four_stream_scope']['scope_statistics'][key]=value
            with self.assertRaises(ValueError): reader.require_scope(row)

    def test_actual_audit_paths_independent_semantics_still_exact(self):
        receipts={}; source={'immutable_CORE':'690'}
        sys.path.insert(0,str(LAB/'adapters'))
        import native_CURRENT_candidate_audit_provenance_gate_v1 as sidecar
        base={'metadata':{'source_sha256':source},'manifest':{'runtime_contract':{'arm':'baseline'},
            'resource_request':{'artifact_root':'/CPU_fixture/baseline'}},'preclips':{}}
        cand={'metadata':{'source_sha256':source},'manifest':{'runtime_contract':{'arm':'candidate'},
            'resource_request':{'artifact_root':'/CPU_fixture/candidate'}},'preclips':{}}
        scalar={'kind':'resum_grpo_native_current_all_action_audit_v1','calls':140,'actions':48238,
            'nonempty_compaction_intervals':12,'mean_abs_error':1e-6,'max_abs_error':7e-6,
            'mean_limit':.02,'max_limit':.10,'strict_native_current_behavior_parity_passed':True}
        left={**scalar,'audit_receipts':{}};right={**scalar,'audit_receipts':{}}
        offset=0
        for rank in range(6):
            segments=[]
            for index in range((24,24,23,23,23,23)[rank]):
                count=344+(offset<78)
                segments.append({'rollout_id':'original','segment_index':offset,'resum_segment_index':offset,
                    'positions':list(range(count)),'current_logprobs':[-.1]*count,'behavior_logprobs':[-.1]*count})
                offset+=1
            for arm,metrics,contract in (('baseline',left,base['manifest']['runtime_contract']),('candidate',right,cand['manifest']['runtime_contract'])):
                path=f'/CPU_fixture/{arm}/updated_initial_behavior_audit/audit-rank{rank}.json'
                metrics['audit_receipts'][str(rank)]={'path':path,'sha256':str(rank)*64}
                receipts[path]={'kind':'resum_grpo_native_current_all_action_audit_rank_v1','rank':rank,
                    'source_sha256':source,'runtime_contract':contract,'metrics':scalar,
                    'raw_segments':copy.deepcopy(segments)}
        base['preclips']={key:{'parity':left} for key in reader.RANKS}
        cand['preclips']={key:{'parity':right} for key in reader.RANKS}
        with patch.object(sidecar.core,'checked',side_effect=lambda ref:receipts[ref['path']]):
            reader.require_parity_pair(left,right,base,cand,sidecar.audit_bundle)
            changed=receipts['/CPU_fixture/candidate/updated_initial_behavior_audit/audit-rank5.json']['raw_segments'][0]
            changed['current_logprobs'][0]=-.100001
            with self.assertRaisesRegex(ValueError,'segment/action semantics'):
                reader.require_parity_pair(left,right,base,cand,sidecar.audit_bundle)
            changed['current_logprobs'].pop()
            with self.assertRaisesRegex(ValueError,'all-action arrays'):
                reader.require_parity_pair(left,right,base,cand,sidecar.audit_bundle)

    def test_scalar_optimizer_tensor_raw_signed_zero_and_step(self):
        import torch
        self.assertEqual(os.environ['CUDA_VISIBLE_DEVICES'],'');self.assertFalse(torch.cuda.is_initialized())
        self.assertTrue(reader.exact_tree({'step':torch.tensor(5.),'params':[1]}, {'step':torch.tensor(5.),'params':[1]},torch))
        self.assertFalse(reader.exact_tree(torch.tensor(0.),torch.tensor(-0.),torch))
        self.assertFalse(reader.exact_tree({'step':torch.tensor(4.)},{'step':torch.tensor(5.)},torch))
        self.assertFalse(reader.exact_tree(True,1,torch))
        self.assertFalse(torch.cuda.is_initialized())

    def test_canonical_original_fresh_optimizer_avoids_CPU_DTENSOR_decode(self):
        import torch
        canonical={'sha256':'1'*64,'tensor_count':660,'optimizer_step_values':[5.]*220}
        with tempfile.TemporaryDirectory() as directory:
            roots=[Path(directory)/name for name in ('B','C')]
            for index,root in enumerate(roots):
                root.mkdir();(root/'optimizer-rank0.pt').write_bytes(b'not_CPU_DTENSOR_pickle'+bytes([index]))
                (root/'rng-rank0.pt').write_bytes(b'identical_RNG_serialization')
            pair=[{'checkpoint':str(root),'rank_state_sha256':{'0':{name:reader.sha(root/(name+'-rank0.pt'))
                for name in ('optimizer','rng')}}} for root in roots]
            with patch.object(torch,'load',side_effect=AssertionError('DTENSOR CPU unpickle must not run')):
                result=reader.compare_saved_state(*pair,'0',{'optimizer_state':canonical},{'optimizer_state':canonical})
                self.assertFalse(result['optimizer']['payload_file_hash_equal'])
                self.assertEqual(result['optimizer']['comparison_method'],'original_live_DTENSOR_to_local_canonical_tensor_scalar_digest')
                changed={**canonical,'sha256':'2'*64}
                with self.assertRaisesRegex(ValueError,'optimizer tensor/scalar digest'):
                    reader.compare_saved_state(*pair,'0',{'optimizer_state':canonical},{'optimizer_state':changed})
        self.assertFalse(torch.cuda.is_initialized())

    def test_tiny_actual_FP32_BF16_payload_no_new_tolerance(self):
        import torch
        from safetensors.torch import save_file
        self.assertFalse(torch.cuda.is_initialized())
        with tempfile.TemporaryDirectory() as directory:
            paths=[Path(directory)/name for name in ('B.safetensors','C.safetensors')]
            value=torch.tensor([1.,0.]);tensors={'q.local_fp32':value,'q.local_bf16':value.bfloat16()}
            for path in paths:save_file(tensors,str(path))
            rows=[{'parameter_name':'q','original_gradient_dtype':'torch.float32','local_shape':[2],'global_shape':[2]}]
            metadata={'named_local_gradients':rows,'optimizer_param_groups':[{'lr':1e-5}],
                'candidate_gradients_before_clipping':True,'comparison_tolerance':None}
            pair=[{**metadata,'path':str(path),'sha256':reader.sha(path)} for path in paths]
            self.assertEqual(reader.compare_gradients(*pair)['local_elements'],2)
            tensors['q.local_fp32']=torch.tensor([1.,-0.]);save_file(tensors,str(paths[1]));pair[1]['sha256']=reader.sha(paths[1])
            with self.assertRaisesRegex(ValueError,'raw bytes differ'):reader.compare_gradients(*pair)
        self.assertFalse(torch.cuda.is_initialized())

if __name__=='__main__':unittest.main()
