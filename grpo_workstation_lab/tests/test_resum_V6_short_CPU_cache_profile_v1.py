"""CPU checks for the new storage/attention lifecycle, source and reader gates."""
import ast
import copy
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[2];LAB=ROOT/'grpo_workstation_lab'
sys.path[:0]=[str(LAB/'adapters'),str(LAB/'orchestration')]
import torch
import resum_grpo_training_native_value_v6 as old
import resum_grpo_training_native_value_v6_short_CPU_cache_v1 as learner
import native_V6_short_CPU_cache_source_compatibility_v1 as profile
import launch_resum_native_K6_update_parent_v5 as parent
import single5090_native_policy_actor_parent_v5 as actor
import launch_fresh_grounded_K6_PP1_three_actor_task5_24_parent_v4 as collector
import resum_native_K6_restore_only_v3 as restore
import launch_resum_native_K6_restore_parent_v4 as restore_parent
import launch_BASE_cache_matched_cycle_parent_v1 as diagnostic


class ProfileTests(unittest.TestCase):
    def setUp(self):
        self.assertEqual(os.environ.get('CUDA_VISIBLE_DEVICES'),'')
        self.assertFalse(torch.cuda.is_initialized())
        self.prior=torch.are_deterministic_algorithms_enabled(),torch.is_deterministic_algorithms_warn_only_enabled()
        self.workspace=os.environ.get('CUBLAS_WORKSPACE_CONFIG')

    def tearDown(self):
        torch.use_deterministic_algorithms(self.prior[0],warn_only=self.prior[1])
        if self.workspace is None:os.environ.pop('CUBLAS_WORKSPACE_CONFIG',None)
        else:os.environ['CUBLAS_WORKSPACE_CONFIG']=self.workspace
        self.assertFalse(torch.cuda.is_initialized())

    def strict(self):
        os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8';torch.use_deterministic_algorithms(True,warn_only=False)

    def test_exact_core_and_new_truthful_contract(self):
        for name in ('_update','paper_segment_loss','backward_segment','native_surrogate_value','save_adapter','restore_resume','_parent_admission'):
            self.assertIs(getattr(learner,name).__code__,getattr(old,name).__code__)
            self.assertIs(getattr(learner,name).__globals__,learner.__dict__)
        self.assertIs(learner._legacy_guarded_step_core.__code__,old.guarded_optimizer_step.__code__)
        learner.configure_policy_factory('qat_bf16_recomputed_policy_v25');old.configure_policy_factory('qat_bf16_recomputed_policy_v25')
        self.assertEqual(learner.CONTRACT,{**old.CONTRACT,**profile.CONTRACT_DELTA})
        self.assertNotEqual(learner.SOURCE_RECORD,old.SOURCE_RECORD)
        self.assertEqual(learner.ADMISSIONS,old.ADMISSIONS)
        self.assertEqual(learner.CONTRACT['kind'],'resum_grpo_training_native_value_v6')
        self.assertEqual(learner.HEAD_MODE,old.HEAD_MODE)
        with self.assertRaises(ValueError):learner.configure_policy_factory('qat_bf16_recomputed_policy_v26')

    def test_reader_and_parent_effective_bindings(self):
        self.assertIs(actor.updated,profile);self.assertIs(collector.export_reader,profile)
        self.assertIs(restore.learner,learner);self.assertEqual(parent.LEARNER,Path(learner.__file__))
        self.assertEqual(parent.REGISTRY,old.ADMISSIONS);self.assertEqual(restore_parent.update.REGISTRY,old.ADMISSIONS)
        self.assertIs(restore.checkpoint_identity.__code__,restore._profile_restore_source.checkpoint_identity.__code__)
        self.assertIs(restore.initial_native_audit.__code__,restore._profile_restore_source.initial_native_audit.__code__)
        self.assertIs(restore_parent._profile_restore_actual_inputs.__globals__,restore_parent.__dict__)
        self.assertIs(collector.cpu_updated_ready.__globals__,collector.__dict__)
        self.assertEqual(collector.RUNNER.name,'fresh_grounded_K6_capture_PP1_three_actor_v3.py')
        self.assertEqual(collector.ENTRY.name,'fresh_grounded_K6_group_entry_PP1_three_actor_task5_24_v2.py')
        self.assertEqual(profile.configure_actual_export.__code__,profile.legacy_export.configure_actual_export.__code__)

    def test_long_and_unknown_state_select_original(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'prepared.json';args=SimpleNamespace(rollouts=path,policy_version='native-p2',cache_qualification={'path':'unused','sha256':'0'*64})
            for combined,actions in ((32768,8),(9896,2048),(8768,2032),(8767,2033)):
                path.write_text(json.dumps([{'policy_checkpoint':'1'*64,'segments':[{'input_ids':[0]*combined,'action_mask':[False]*(combined-actions)+[True]*actions}]}]))
                with patch.object(profile,'qualification_gate',side_effect=AssertionError('must not be read')):
                    self.assertFalse(learner.selection(args)['whole_CPU_cache_enabled'])
            path.write_text(json.dumps([{'policy_checkpoint':'1'*64,'segments':[{'input_ids':[0]*8767,'action_mask':[False]*6735+[True]*2032}]}]))
            with patch.object(profile,'checked',return_value={'qualified_current_policy':{'version':'base','checkpoint':profile.adapter.BASE_SHA}}),patch.object(profile,'qualification_gate',side_effect=AssertionError('BASE cannot qualify nonzero')):
                self.assertFalse(learner.selection(args)['whole_CPU_cache_enabled'])
            args.cache_qualification=None
            self.assertFalse(learner.selection(args)['whole_CPU_cache_enabled'])

    def test_fallback_storage_objects_functions_flags_unchanged(self):
        packed=learner.packed
        before=(packed._current_layer,packed._native_prepared,packed.cache_readout,packed.CPU_LIMIT_BYTES,packed._CPU_CACHE,packed._GPU_CACHE,packed._METRICS)
        with learner.storage_scope(None,{'whole_CPU_cache_enabled':False}) as state:
            self.assertIsNone(state)
            after=(packed._current_layer,packed._native_prepared,packed.cache_readout,packed.CPU_LIMIT_BYTES,packed._CPU_CACHE,packed._GPU_CACHE,packed._METRICS)
            self.assertTrue(all(a is b for a,b in zip(before,after)))
        self.assertEqual(torch.are_deterministic_algorithms_enabled(),self.prior[0])

    def test_lazy_activation_retention_step_release_and_failure_cleanup(self):
        self.strict();packed=learner.packed;events=[]
        bindings=(packed._current_layer,packed._native_prepared,packed.cache_readout,packed.CPU_LIMIT_BYTES,packed._CPU_CACHE,packed._GPU_CACHE,packed._METRICS)
        selected={'whole_CPU_cache_enabled':True}
        fake_policy=SimpleNamespace()
        class Attention:
            def __enter__(self):events.append('attention_enter')
            def __exit__(self,*args):events.append('attention_exit')
        fake_factory=SimpleNamespace(init_policy=lambda *args,**kwargs:(fake_policy,None))
        with patch.object(learner,'_legacy_configure_core',side_effect=lambda name:setattr(learner,'factory',fake_factory)),patch.object(learner,'attention_scope',side_effect=lambda policy,branch:Attention()),patch.object(profile,'actual_memory_gate',side_effect=lambda *args,**kwargs:events.append('memory')),patch.object(learner,'_legacy_guarded_step_core',side_effect=lambda *args:events.append('step')):
            with learner.storage_scope(None,selected) as state:
                self.assertEqual(packed.CPU_LIMIT_BYTES,profile.ORIGINAL_CPU_BYTES)
                learner.configure_policy_factory('qat_bf16_recomputed_policy_v25')
                learner.factory.init_policy(None,None)
                packed._current_layer(0,0)
                self.assertEqual(packed.CPU_LIMIT_BYTES,profile.FULL_CPU_BYTES)
                packed._CPU_CACHE['original-buffer']=('q','s')
                packed._current_layer(0,1)
                self.assertIn('original-buffer',packed._CPU_CACHE)
                learner._PROFILE_ARGS=None
                learner.guarded_optimizer_step(None,None)
                self.assertTrue(state['released']);self.assertFalse(packed._CPU_CACHE)
                self.assertEqual(events[-3:],['attention_exit','memory','step'])
                self.assertIs(learner.factory,fake_factory)
            with self.assertRaisesRegex(ValueError,'injected'):
                with learner.storage_scope(None,selected):
                    learner.configure_policy_factory('qat_bf16_recomputed_policy_v25');learner.factory.init_policy(None,None)
                    packed._current_layer(0,0)
                    raise ValueError('injected')
        after=(packed._current_layer,packed._native_prepared,packed.cache_readout,packed.CPU_LIMIT_BYTES,packed._CPU_CACHE,packed._GPU_CACHE,packed._METRICS)
        self.assertTrue(all(a is b for a,b in zip(bindings,after)))
        self.assertIsNone(learner._PROFILE_SCOPE)

    def test_real_attention_scope_restores_all60_config_objects(self):
        self.strict()
        from short_local_head8_six_call_comparison_v1 import attention_scope
        configs=[SimpleNamespace(_attn_implementation='gemma_tiled_efficient_training_v8') for _ in range(61)]
        policy=SimpleNamespace(config=configs[0],text_model=SimpleNamespace(layers=[SimpleNamespace(self_attn=SimpleNamespace(config=item)) for item in configs[1:]]))
        with self.assertRaisesRegex(ValueError,'injected'):
            with attention_scope(policy,'short_local_head8'):
                self.assertTrue(all(config._attn_implementation=='gemma_short_local_head8_attention_v1' for config in configs))
                raise ValueError('injected')
        self.assertTrue(all(config._attn_implementation=='gemma_tiled_efficient_training_v8' for config in configs))

    def test_strict_mode_and_fallback_reject_wrong_flags(self):
        torch.use_deterministic_algorithms(False)
        with self.assertRaises(ValueError):
            with learner.storage_scope(None,{'whole_CPU_cache_enabled':True}):pass
        self.strict();torch.use_deterministic_algorithms(True,warn_only=True)
        with self.assertRaises(ValueError):learner.strict_mode()
        with patch.object(learner,'selection',return_value={'whole_CPU_cache_enabled':False}),patch.object(learner,'_legacy_update_core',side_effect=AssertionError('must not reach original update')):
            with self.assertRaises(ValueError):learner.update(SimpleNamespace())

    def test_tiny_all6_same_profile_resume_hash_and_consumption(self):
        from safetensors.torch import save_file
        with tempfile.TemporaryDirectory() as tmp:
            directory=Path(tmp);packet=directory/'packet.json';source={'fixture':'1'*64};packet.write_text(json.dumps({'source_sha256':source}))
            weights={'lora_A.weight':torch.zeros(2,2,dtype=torch.bfloat16),'lora_B.weight':torch.ones(2,2,dtype=torch.bfloat16)}
            checksum=learner.adapter_checksum(weights);save_file(weights,directory/'adapter_model.safetensors')
            (directory/'adapter_manifest.json').write_text(json.dumps({'tensor_sha256':checksum,'safetensors_file_sha256':profile.sha(directory/'adapter_model.safetensors'),'adapter_dtype':'bfloat16'}))
            hashes={}
            for rank in range(6):
                for name in ('optimizer','rng'):torch.save({'rank':rank},directory/f'{name}-rank{rank}.pt')
                hashes[str(rank)]={name:profile.sha(directory/f'{name}-rank{rank}.pt') for name in ('optimizer','rng')}
            state={'contract':learner.CONTRACT,'base_sha256':'2'*64,'policy_version':'native-p3','adapter_sha256':checksum,'applied_prepared_sha256':['3'*64],'updates_completed':1,'source_sha256':source,'rank_state_sha256':hashes}
            (directory/'training_state.json').write_text(json.dumps(state))
            with patch.object(learner,'SOURCE_RECORD',packet),patch.object(profile,'source_pins',return_value=source),patch.object(profile,'verify_profile_completion'),patch.object(learner,'_RESUME_COMPATIBILITY',None):
                self.assertEqual(learner.verify_resume(directory,'native-p3',checksum,'2'*64,'4'*64),state)
                with self.assertRaises(ValueError):learner.verify_resume(directory,'native-p3',checksum,'2'*64,'3'*64)
                (directory/'rng-rank5.pt').unlink()
                with self.assertRaises(FileNotFoundError):learner.verify_resume(directory,'native-p3',checksum,'2'*64,'4'*64)

    def test_actual_legacy_V4_states_and_original_PP3_compatibility_preserved(self):
        directory=LAB/'experiments/RESUMNATIVEK6UPDATE1/updated'
        original=json.loads((directory/'training_state.json').read_text())
        saved={path.name:profile.sha(path) for path in directory.iterdir() if path.is_file()}
        receipt=directory.parent/'root_V4_to_V6_full6_compatibility_v1.json';link={'path':str(receipt),'sha256':profile.sha(receipt)}
        original_sha=profile.sha
        with patch.object(profile,'sha',side_effect=lambda path:'0'*64 if Path(path)==profile.PACKET else original_sha(path)):
            result=profile.make_compatibility(directory,link)
        self.assertEqual(result['original_contract'],original['contract']);self.assertEqual(result['rank_state_sha256'],original['rank_state_sha256'])
        self.assertEqual(result['original_V6_compatibility'],link)
        self.assertEqual(saved,{path.name:profile.sha(path) for path in directory.iterdir() if path.is_file()})
        with self.assertRaises(ValueError):profile.make_compatibility(directory,None)

    def test_restore_AST_changes_only_reader_import_and_mode_call(self):
        current=copy.deepcopy(restore._restore_profile_run);expected=copy.deepcopy(restore._profile_restore_source._run_tree)
        current.body[0].body=[node for node in current.body[0].body if not (isinstance(node,ast.Expr) and ast.unparse(node)=='restore_mode(metadata)')]
        for node in ast.walk(current):
            if isinstance(node,ast.Import):
                for alias in node.names:
                    if alias.name=='resum_grpo_training_native_value_v6_short_CPU_cache_v1':alias.name='resum_grpo_training_native_value_v6'
        self.assertEqual(ast.dump(current,include_attributes=False),ast.dump(expected,include_attributes=False))

    def test_missing_actual_qualification_and_default_parent_dry(self):
        with self.assertRaises((FileNotFoundError,ValueError)):profile.qualification_gate({'path':str(LAB/'reports/UNCREATED_actual_cache_qualification.json'),'sha256':'0'*64})
        manifest,ready=parent.build(SimpleNamespace(rollouts=None,provenance=None,execute=False))
        self.assertIsNone(manifest);self.assertFalse(ready['GPU_launch_performed'])
        manifest,ready=restore_parent.build(SimpleNamespace(update=None,execute=False))
        self.assertIsNone(manifest);self.assertFalse(ready['launch_admitted'])

    def test_missing_wrong_state_or_backend_capacity_takes_original(self):
        state={'version':'native-p2','checkpoint':'1'*64};spec={'path':'fixture','sha256':'0'*64}
        for row in ({'qualified_current_policy':state},
            {'qualified_current_policy':{'version':'base','checkpoint':profile.adapter.BASE_SHA}},
            {'qualified_current_policy':state,'actual_nonzero_policy_capacity':spec}):
            with patch.object(profile,'checked',side_effect=lambda link:row if link==spec else {}):
                self.assertFalse(profile.qualified_state_available(spec,state))

    def test_actual_BASE_policy_URI_and_separate_hash_are_preserved(self):
        records=json.loads((LAB/'experiments/FRESHHEADK6FASTAPI5BOOT3/prepared_rollouts.json').read_text())
        self.assertEqual(records[0]['policy_checkpoint'],profile.BASE_POLICY_CHECKPOINT)
        self.assertEqual(records[0]['base_checkpoint_sha256'],profile.adapter.BASE_SHA)
        policy={'version':'base','checkpoint':records[0]['policy_checkpoint']};spec={'path':'fixture','sha256':'0'*64}
        row={'qualified_current_policy':policy,'base_checkpoint_sha256':profile.adapter.BASE_SHA}
        with patch.object(profile,'checked',return_value=row):self.assertTrue(profile.qualified_state_available(spec,policy))
        for wrong in (profile.adapter.BASE_SHA,'wrong-base-policy'):
            substituted={'version':'base','checkpoint':wrong}
            with patch.object(profile,'checked',return_value={**row,'qualified_current_policy':substituted}):
                self.assertFalse(profile.qualified_state_available(spec,substituted))
        with patch.object(profile,'checked',return_value={**row,'base_checkpoint_sha256':'0'*64}):
            self.assertFalse(profile.qualified_state_available(spec,policy))

    def test_current_capacity_requires_actual_raw_mode_owner_UUID_and_export(self):
        state={'version':'native-p2','checkpoint':'1'*64};pins={'fixture-source':'2'*64}
        link=lambda name:{'path':str(LAB/'experiments'/name),'sha256':'3'*64}
        cap_link,manifest_link,owner_link,export_link=map(link,('capacity.json','manifest.json','owner.json','updated/training_state.json'))
        rank_links={str(rank):link('rank%d.json'%rank) for rank in range(6)}
        mode={'qualified_current_policy':state,'native_storage_profile':profile.PROFILE,'whole_CPU_cache_enabled':True,
            'short_local_head8_enabled':True,'COMMON_deterministic_algorithms':True,'COMMON_warn_only':False,
            'CUBLAS_WORKSPACE_CONFIG':':4096:8','maximum_combined_tokens':8767,'maximum_action_tokens':2032}
        manifest={**mode,'unit':'fixture.service','source_sha256':pins,'current_export_training_state':export_link,
            'resource_request':{'physical_gpu_indices':list(range(6)),'host_ram_peak_gib_estimate':160,'host_ram_reserve_gib':32}}
        owner={'unit':'fixture.service','invocation_id':'fixture','control_group':'/fixture.service'}
        exported={'policy_version':state['version'],'adapter_sha256':state['checkpoint'],'base_sha256':profile.adapter.BASE_SHA,
            'updates_completed':2,'rank_state_sha256':{str(rank):{'optimizer':'4'*64,'rng':'5'*64} for rank in range(6)}}
        inventory=json.loads((LAB/'inventory/hardware.json').read_text())['gpus']
        raw={str(rank):{**mode,'rank':rank,'optimizer_steps':0,'status':'actual_nonzero_policy_combined_capacity_forward_backward_complete',
            'current_boot_id':profile.current_boot(),'manifest_sha256':'3'*64,'invocation_id':'fixture','source_sha256':pins,
            'worker_cgroup':'0::/fixture.service','physical_index':rank,'gpu_uuid':inventory[rank]['uuid'],
            'worker_pid':100+rank,'worker_start_ticks':1000+rank,'initial_adapter_sha256':state['checkpoint'],
            'initial_optimizer_rng_state_sha256':exported['rank_state_sha256'][str(rank)],
            'all60_actual_selected_nonzero_adapter_bytes_verified':True,'actual_forward_backward_pass':True,
            'cache_released_after_backward':True,'actual_unit_memory_peak_bytes':150*2**30,'actual_cgroup_memory_max_bytes':192*2**30,
            'all_adapter_gradients_finite':True,'frozen_base_parameters_with_grad':0} for rank in range(6)}
        proof_pins={str(Path(spec['path']).relative_to(ROOT)):spec['sha256'] for spec in (manifest_link,owner_link,export_link,*rank_links.values())}
        capacity={**mode,'kind':'ROOT_V6_short_CPU_cache_nonzero_policy_capacity_v1','status':'pass','current_boot_id':profile.current_boot(),
            'CPU_cache_limit_bytes':profile.FULL_CPU_BYTES,'optimizer_steps':0,'all_six_actual_forward_backward_pass':True,
            'all60_actual_selected_nonzero_adapter_bytes_verified':True,'actual_pre_cache_unit_memory_peak_bytes':50*2**30,
            'actual_unit_memory_peak_bytes':150*2**30,'actual_cgroup_memory_max_bytes':192*2**30,'all6_raw_rank_results':rank_links,
            'manifest':manifest_link,'parent_owned':owner_link,'current_export_training_state':export_link,'source_and_raw_proofs':proof_pins}
        def checked(spec):
            if spec==cap_link:return capacity
            if spec==manifest_link:return manifest
            if spec==owner_link:return owner
            if spec==export_link:return exported
            return raw[next(rank for rank,value in rank_links.items() if value==spec)]
        with patch.object(profile,'checked',side_effect=checked),patch.object(profile,'source_pins',return_value=pins),patch.object(profile,'sha',return_value='3'*64),patch.object(profile,'configure_actual_export'):
            self.assertEqual(profile.verify_nonzero_capacity({'actual_nonzero_policy_capacity':cap_link},state),capacity)
            for key,value in (('COMMON_deterministic_algorithms',False),('maximum_action_tokens',2048),
                ('gpu_uuid',inventory[1]['uuid']),('worker_cgroup','0::/other.service'),
                ('initial_adapter_sha256','0'*64),('actual_forward_backward_pass',False),('status','failed')):
                previous=raw['0'][key];raw['0'][key]=value
                with self.assertRaises(ValueError):profile.verify_nonzero_capacity({'actual_nonzero_policy_capacity':cap_link},state)
                raw['0'][key]=previous
            exported['adapter_sha256']='0'*64
            with self.assertRaises(ValueError):profile.verify_nonzero_capacity({'actual_nonzero_policy_capacity':cap_link},state)

    def test_qualification_cannot_promote_partial_control_or_CPU_packet(self):
        spec={'path':str(LAB/'reports/fixture_CPU_only_qualification.json'),'sha256':'0'*64}
        row={'kind':profile.QUALIFICATION_KIND,'status':'pass','current_boot_id':profile.current_boot(),
            'profile':profile.PROFILE,'comparison_tolerance':None,'root_short_cache_execution_qualified':False,
            'production_source_packet':{'path':str(profile.PACKET),'sha256':'1'*64}}
        with patch.object(profile,'checked',return_value=row),patch.object(profile,'sha',return_value='1'*64):
            with self.assertRaises(ValueError):profile.qualification_gate(spec)
            row['root_short_cache_execution_qualified']=True;row['independent_profile_source_review']=spec
            row['actual_control_resolution']=spec
            row['actual_matched_complete_cycle']=spec
            with patch.object(profile,'profile_review'),patch.object(profile.control,'verify',return_value={'branch_backend':{'control_deterministic_algorithms':True}}),patch.object(diagnostic,'verify_complete_cycle',side_effect=ValueError('actual full144 cycle absent')):
                with self.assertRaisesRegex(ValueError,'actual full144'):profile.qualification_gate(spec)


if __name__=='__main__':unittest.main(verbosity=2)
