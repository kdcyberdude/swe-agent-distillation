"""CPU-only current-group predicates and fresh bindings; no runtime qualification."""
import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[2];LAB=ROOT/'grpo_workstation_lab'
sys.path[:0]=[str(LAB/'adapters'),str(LAB/'orchestration')]
import torch
import native_V6_short_CPU_cache_source_compatibility_v1 as prior_profile
import native_V6_short_CPU_cache_source_compatibility_v2 as profile
import resum_grpo_training_native_value_v6_short_CPU_cache_v1 as prior_learner
import resum_grpo_training_native_value_v6_short_CPU_cache_v2 as learner
import launch_resum_native_K6_update_parent_v5 as prior_update
import launch_resum_native_K6_update_parent_v6 as update
import resum_native_K6_restore_only_v3 as prior_restore
import resum_native_K6_restore_only_v4 as restore
import launch_resum_native_K6_restore_parent_v4 as prior_restore_parent
import launch_resum_native_K6_restore_parent_v5 as restore_parent


class CurrentGeometryTests(unittest.TestCase):
    def setUp(self):
        self.assertEqual(os.environ.get('CUDA_VISIBLE_DEVICES'),'');self.assertFalse(torch.cuda.is_initialized())

    def tearDown(self):self.assertFalse(torch.cuda.is_initialized())

    def test_frozen493_506_514_exact_and_actual_p2_resume_link(self):
        for name,count in (('resum_V6_short_CPU_cache_profile_v2_CPU_candidate.json',493),
                ('V6_nonzero_short_combined_capacity_v1_CPU_candidate.json',506),
                ('V6_nonzero_short_combined_capacity_v2_CPU_candidate.json',514)):
            row=json.loads((LAB/'reports'/name).read_text());self.assertEqual(len(row['source_sha256']),count)
            self.assertTrue(all(hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==sha for path,sha in row['source_sha256'].items()))
        actual=profile.checked(profile.P2_FRESH_RESUME)
        self.assertEqual(len(actual['source_and_raw_proofs']),669)
        self.assertTrue(actual['all6_fresh_resume_exact']);self.assertEqual(actual['campaign_optimizer_updates_complete'],2)
        self.assertEqual(profile.WITNESS_PACKET_SHA,profile.sha(profile.witness.PACKET))

    def rollout_args(self,directory,combined=9896,actions=2048):
        path=Path(directory)/'prepared.json';provenance=Path(directory)/'provenance.json';native=Path(directory)/'native.json'
        path.write_text(json.dumps([{'policy_checkpoint':'1'*64,'segments':[{'input_ids':[0]*combined,
            'action_mask':[False]*(combined-actions)+[True]*actions}]}]))
        provenance.write_text('{}');native.write_text('{}')
        return SimpleNamespace(rollouts=path,provenance=provenance,native_current_values=native,
            policy_version='native-p2',cache_qualification={'path':'CPU_NOT_ACTUAL','sha256':'0'*64})

    def test_unknown_unearned_and_original32768_fallback(self):
        with tempfile.TemporaryDirectory() as directory:
            args=self.rollout_args(directory,32768,8)
            with patch.object(profile,'qualified_state_available',side_effect=AssertionError('long path cannot read qualification')):
                result=learner.selection(args)
            self.assertFalse(result['whole_CPU_cache_enabled']);self.assertFalse(result['short_local_head8_enabled'])
            self.assertEqual(result['effective_CPU_cache_limit_bytes'],306561024)
            self.assertEqual(result['effective_attention_backend'],'gemma_tiled_efficient_training_v8')
            self.assertFalse(result['strict_COMMON_deterministic_algorithms']);self.assertIsNone(result['CUBLAS_WORKSPACE_CONFIG'])
            args=self.rollout_args(directory);args.cache_qualification=None
            with patch.object(profile,'qualified_state_available',side_effect=AssertionError('missing qualification')):
                self.assertFalse(learner.selection(args)['whole_CPU_cache_enabled'])
            args.cache_qualification={'path':str(Path(directory)/'uncreated.json'),'sha256':'0'*64}
            self.assertFalse(learner.selection(args)['whole_CPU_cache_enabled'])

    def test_stale_wrong_policy_and_exact_group_bytes_fallback_bad_sha_refuses(self):
        with tempfile.TemporaryDirectory(dir=LAB/'reports') as directory:
            args=self.rollout_args(directory);path=Path(directory)/'invalid_CPU_predicate.json'
            state={'version':args.policy_version,'checkpoint':'1'*64};group=profile.group_links(args)
            row={'qualified_current_policy':state,'qualified_group':group,'current_boot_id':profile.current_boot(),
                'status':'CPU_ONLY_NOT_QUALIFIED','root_short_cache_execution_qualified':False}
            for changes in ({},{'status':'pass','root_short_cache_execution_qualified':True,'current_boot_id':'stale'},
                    {'qualified_current_policy':{'version':'native-p3','checkpoint':'1'*64}},
                    {'qualified_group':{**group,'native_current_values':{'path':'changed','sha256':'2'*64}}}):
                path.write_text(json.dumps({**row,**changes}));spec={'path':str(path),'sha256':profile.sha(path)}
                with patch.object(profile,'qualification_gate',side_effect=AssertionError('invalid tuple cannot qualify')):
                    self.assertFalse(profile.qualified_state_available(spec,state,group))
            with self.assertRaises(ValueError):profile.qualified_state_available({'path':str(path),'sha256':'0'*64},state,group)

    def test_current_observed_bounds_are_not_cartesian_or_later_group(self):
        with tempfile.TemporaryDirectory() as directory:
            args=self.rollout_args(directory)
            with patch.object(profile,'qualified_state_available',return_value=True) as predicate,patch.object(profile,'qualification_gate',return_value={'maximum_combined_tokens':9896,'maximum_action_tokens':2048}):
                selected=learner.selection(args)
                self.assertTrue(selected['whole_CPU_cache_enabled']);self.assertTrue(selected['short_local_head8_enabled'])
                self.assertEqual(predicate.call_args.args[1],{'version':'native-p2','checkpoint':'1'*64})
                self.assertEqual(predicate.call_args.args[2],profile.group_links(args))
                self.assertEqual(selected['effective_CPU_cache_limit_bytes'],profile.FULL_CPU_BYTES)
                self.assertTrue(selected['strict_COMMON_deterministic_algorithms'])
                for combined,actions in ((9897,2048),(9896,2049)):
                    self.assertFalse(learner.selection(self.rollout_args(directory,combined,actions))['whole_CPU_cache_enabled'])

    def capacity_fixture(self,directory):
        root=Path(directory);export=LAB/'experiments/RESUMNATIVEK6UPDATE2/updated'
        exported=json.loads((export/'training_state.json').read_text());state={'version':'native-p2','checkpoint':exported['adapter_sha256']}
        links={}
        for name in ('prepared_rollouts','provenance','native_current_values'):
            path=root/(name+'.json');path.write_text('{}');links[name]={'path':str(path),'sha256':profile.sha(path)}
        (root/'manifest.json').write_text(json.dumps({'partition':'train','iteration':3}))
        base={'path':'CPU_ONLY_BASE_QUALIFICATION','sha256':'3'*64}
        manifest={'capacity_CPU_packet':{'path':str(profile.witness.PACKET),'sha256':profile.WITNESS_PACKET_SHA},
            'qualified_current_policy':state,'actual_earned_BASE_combined_qualification':base,
            'native_storage_profile':profile.PROFILE,'whole_CPU_cache_enabled':True,'short_local_head8_enabled':True,
            'COMMON_deterministic_algorithms':True,'COMMON_warn_only':False,'CUBLAS_WORKSPACE_CONFIG':':4096:8',
            'current_export_training_state':{'path':str(export/'training_state.json'),'sha256':profile.sha(export/'training_state.json')},
            'benchmark_prepared_rollouts':links['prepared_rollouts']['path'],'benchmark_provenance':links['provenance']['path'],
            'benchmark_native_current_values':links['native_current_values']['path'],
            'source_sha256':{str(Path(link['path']).relative_to(ROOT)):link['sha256'] for link in links.values()}}
        baseline=51*2**30;extra=6*profile.FULL_CPU_BYTES
        admission={'same_unit_baseline_memory_peak_bytes':baseline,'whole_CPU_cache_memory_eligible':True,
            'additional_six_private_full_caches_bytes':extra,'counterfactual_peak_upper_bound_bytes':baseline+extra,
            'host_MemAvailable_bytes':extra+profile.RESERVE_BYTES,'actual_owner_invocation_id':'CPU_NOT_RUNTIME'}
        actual={'manifest':manifest,'owner':{'invocation_id':'CPU_NOT_RUNTIME'},'actual_maximum_combined_tokens':9896,
            'actual_maximum_action_tokens':2048,'all6_raw_rank_results':{str(rank):{'actual_pre_cache_unit_memory_peak_bytes':baseline,
                'branches':{'whole_cpu_cache_short_local_head8':{'cache_memory_admission':copy.deepcopy(admission)}}} for rank in range(6)},
            'actual_pre_retirement_closure':{'actual_memory':{'peak_bytes':151*2**30}}}
        proof={'manifest':{'path':str(root/'capacity_manifest_NOT_ACTUAL.json'),'sha256':'4'*64},
            'terminal':{'path':str(root/'terminal_NOT_ACTUAL.json'),'sha256':'5'*64}}
        row={'actual_current_capacity_witness':proof,'actual_BASE_profile_qualification':base,'qualified_group':links,
            'actual_current_export_fresh_resume':profile.P2_FRESH_RESUME}
        original=profile.checked
        def checked(link):
            if link==proof['manifest']:return manifest
            return original(link)
        return row,state,manifest,actual,checked

    def test_frozen514_reader_exact_terminal_group_and_real40a_are_required(self):
        with tempfile.TemporaryDirectory(dir=LAB/'reports') as directory:
            row,state,manifest,actual,checked=self.capacity_fixture(directory)
            with patch.object(profile,'checked',side_effect=checked),patch.object(profile.witness,'verify_actual_capacity',return_value=actual) as verifier,patch.object(profile,'legacy_resume') as resume:
                result=profile.verify_nonzero_capacity(row,state)
                self.assertEqual(result['maximum_combined_tokens'],9896);self.assertEqual(result['maximum_action_tokens'],2048)
                self.assertEqual(result['admitted_fresh_load_highwater_bytes'],51*2**30)
                verifier.assert_called_once_with(Path(row['actual_current_capacity_witness']['manifest']['path']),row['actual_current_capacity_witness']['terminal'])
                resume.assert_called_once();self.assertNotEqual(result['admitted_fresh_load_highwater_bytes'],35*2**30)
                for changes in ({'qualified_group':{}},{'actual_BASE_profile_qualification':{'path':'other','sha256':'0'*64}},
                        {'actual_current_export_fresh_resume':{'path':'invented_empty_six_state.json','sha256':'0'*64}}):
                    with self.assertRaises(ValueError):profile.verify_nonzero_capacity({**row,**changes},state)
                prior=manifest['capacity_CPU_packet'];manifest['capacity_CPU_packet']={'path':str(profile.PACKET),'sha256':'0'*64}
                with self.assertRaises(ValueError):profile.verify_nonzero_capacity(row,state)
                manifest['capacity_CPU_packet']=prior
                with self.assertRaises(ValueError):profile.verify_nonzero_capacity(row,{'version':'native-p3','checkpoint':state['checkpoint']})

    def test_current_common_baseline_memory_numeric_fields_cannot_be_relabelled(self):
        with tempfile.TemporaryDirectory(dir=LAB/'reports') as directory:
            row,state,manifest,actual,checked=self.capacity_fixture(directory)
            with patch.object(profile,'checked',side_effect=checked),patch.object(profile.witness,'verify_actual_capacity',return_value=actual),patch.object(profile,'legacy_resume'):
                admission=actual['all6_raw_rank_results']['0']['branches']['whole_cpu_cache_short_local_head8']['cache_memory_admission']
                for key,value in (('same_unit_baseline_memory_peak_bytes',35*2**30),('whole_CPU_cache_memory_eligible',False),
                        ('counterfactual_peak_upper_bound_bytes',160*2**30+1),('host_MemAvailable_bytes',6*profile.FULL_CPU_BYTES+profile.RESERVE_BYTES-1),
                        ('actual_owner_invocation_id','OTHER')):
                    saved=admission[key];admission[key]=value
                    with self.assertRaises(ValueError):profile.verify_nonzero_capacity(row,state)
                    admission[key]=saved
                actual['actual_pre_retirement_closure']['actual_memory']['peak_bytes']=160*2**30+1
                with self.assertRaises(ValueError):profile.verify_nonzero_capacity(row,state)

    def test_base_geometry_is_separate_and_new_root_gate_cannot_relabel_it(self):
        spec={'path':str(LAB/'reports/CPU_ONLY_UNCREATED_current_qualification.json'),'sha256':'0'*64}
        current={'maximum_combined_tokens':9896,'maximum_action_tokens':2048,'actual_baseline_unit_memory_peak_bytes':51*2**30,
            'actual_candidate_unit_memory_peak_bytes':151*2**30,'actual_cgroup_memory_max_bytes':192*2**30,
            'admitted_fresh_load_highwater_bytes':51*2**30}
        row={'kind':profile.QUALIFICATION_KIND,'status':'pass','current_boot_id':profile.current_boot(),'profile':profile.PROFILE,
            'comparison_tolerance':None,'root_short_cache_execution_qualified':True,
            'production_source_packet':{'path':str(profile.PACKET),'sha256':'1'*64},'base_checkpoint_sha256':profile.adapter.BASE_SHA,
            'independent_profile_source_review':{'path':'CPU_PEER','sha256':'2'*64},'actual_BASE_profile_qualification':{'path':'CPU_BASE','sha256':'3'*64},
            'qualified_current_policy':{'version':'native-p2','checkpoint':'4'*64},
            'qualified_envelope':{key:value for key,value in current.items() if key!='admitted_fresh_load_highwater_bytes'}}
        base={'qualified_current_policy':{'version':'base','checkpoint':profile.BASE_POLICY_CHECKPOINT}}
        with patch.object(profile,'checked',return_value=row),patch.object(profile,'sha',return_value='1'*64),patch.object(profile,'profile_review'),patch.object(prior_profile,'checked',return_value=base),patch.object(prior_profile,'qualification_gate',return_value={'maximum_combined_tokens':8767,'maximum_action_tokens':2032}) as baseline,patch.object(profile,'verify_nonzero_capacity',return_value=current):
            self.assertEqual(profile.qualification_gate(spec),current);baseline.assert_called_once_with(row['actual_BASE_profile_qualification'])
            row['qualified_envelope']['maximum_combined_tokens']=8767
            with self.assertRaises(ValueError):profile.qualification_gate(spec)
            row['qualified_envelope']['maximum_combined_tokens']=9896;base['qualified_current_policy']['checkpoint']=profile.adapter.BASE_SHA
            with self.assertRaises(ValueError):profile.qualification_gate(spec)

    def test_math_release_core_globals_and_exact_execution_bindings(self):
        for name in ('_update','paper_segment_loss','backward_segment','native_surrogate_value','save_adapter','restore_resume',
                '_parent_admission','configure_policy_factory','release_cache','guarded_optimizer_step','update','verify_resume'):
            self.assertIs(getattr(learner,name).__code__,getattr(prior_learner,name).__code__)
            self.assertIs(getattr(learner,name).__globals__,learner.__dict__)
        self.assertIs(learner.storage_scope.__wrapped__.__code__,prior_learner.storage_scope.__wrapped__.__code__)
        self.assertIs(learner.storage_scope.__wrapped__.__globals__,learner.__dict__)
        self.assertIs(learner.profile,profile);self.assertIs(update.profile,profile);self.assertEqual(update.LEARNER,Path(learner.__file__))
        self.assertEqual(update.SOURCE_RECORD if hasattr(update,'SOURCE_RECORD') else update.PACKET,profile.PACKET)
        self.assertIs(restore.learner,learner);self.assertIs(restore.profile,profile);self.assertIs(restore_parent.worker,restore)
        self.assertIs(restore_parent.update,update);self.assertEqual(restore_parent.WORKER,Path(restore.__file__))
        self.assertEqual(restore.SOURCE_RECORD,profile.PACKET);self.assertEqual(restore_parent.PARENT_PACKET,profile.PACKET)
        for module,name in ((update,'_profile_build'),(update,'build'),(restore,'preflight'),(restore,'run'),(restore_parent,'_profile_restore_build'),(restore_parent,'build')):
            self.assertIs(getattr(module,name).__globals__,module.__dict__)

    def test_only_three_one_binding_asts_and_two_reader_imports_change(self):
        for current,previous,before,after in ((update._current_geometry_ready,prior_update._ready_profile_tree,
                'resum_grpo_training_native_value_v6_short_CPU_cache_v1','resum_grpo_training_native_value_v6_short_CPU_cache_v2'),
                (restore._current_geometry_restore_run,prior_restore._restore_profile_run,
                'resum_grpo_training_native_value_v6_short_CPU_cache_v1','resum_grpo_training_native_value_v6_short_CPU_cache_v2')):
            expected=copy.deepcopy(previous);count=0
            for node in ast.walk(expected):
                if isinstance(node,ast.Import):
                    for alias in node.names:
                        if alias.name==before:alias.name=after;count+=1
            self.assertEqual(count,1);self.assertEqual(ast.dump(current,include_attributes=False),ast.dump(expected,include_attributes=False))
        expected=copy.deepcopy(prior_restore_parent._restore_profile_validate_tree)
        for node in ast.walk(expected):
            if isinstance(node,ast.Constant) and isinstance(node.value,str):
                node.value=node.value.replace('import resum_native_K6_restore_only_v3 as restore','import resum_native_K6_restore_only_v4 as restore')
        self.assertEqual(ast.dump(restore_parent._current_geometry_validate,include_attributes=False),ast.dump(expected,include_attributes=False))
        self.assertEqual(profile._reader_changes,{'make_compatibility':1,'verify_actual_export':1})
        self.assertEqual(update._ready_binding_changes,1);self.assertEqual(restore._restore_binding_changes,1)
        self.assertEqual(restore_parent._restore_child_binding_changes,1)

    def test_rebound_scope_lazy_init_release_before_step_and_failure(self):
        flags=torch.are_deterministic_algorithms_enabled(),torch.is_deterministic_algorithms_warn_only_enabled()
        workspace=os.environ.get('CUBLAS_WORKSPACE_CONFIG');os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
        torch.use_deterministic_algorithms(True,warn_only=False)
        packed=learner.packed;events=[];original_factory=learner.factory
        saved=(packed._current_layer,packed.cache_readout,packed.CPU_LIMIT_BYTES,packed._CPU_CACHE,packed._GPU_CACHE,packed._METRICS)
        policy=SimpleNamespace();fake_factory=SimpleNamespace(init_policy=lambda *args:(policy,None))
        class Attention:
            def __enter__(self):events.append('attention_enter')
            def __exit__(self,*args):events.append('attention_exit')
        try:
            with patch.object(learner,'_legacy_configure_core',side_effect=lambda name:setattr(learner,'factory',fake_factory)),patch.object(learner,'attention_scope',side_effect=lambda *args:Attention()),patch.object(profile,'actual_memory_gate',side_effect=lambda *args,**kwargs:events.append('memory')),patch.object(learner,'_legacy_guarded_step_core',side_effect=lambda *args:events.append('step')):
                with learner.storage_scope(None,{'whole_CPU_cache_enabled':True}) as state:
                    self.assertIs(learner._PROFILE_SCOPE,state);self.assertIsNone(prior_learner._PROFILE_SCOPE)
                    self.assertEqual(packed.CPU_LIMIT_BYTES,profile.ORIGINAL_CPU_BYTES)
                    learner.configure_policy_factory('qat_bf16_recomputed_policy_v25');learner.factory.init_policy(None,None)
                    packed._current_layer(0,0);packed._CPU_CACHE['CPU-buffer']=('q','s');packed._current_layer(0,1)
                    self.assertIn('CPU-buffer',packed._CPU_CACHE);self.assertEqual(packed.CPU_LIMIT_BYTES,profile.FULL_CPU_BYTES)
                    learner._PROFILE_ARGS=None;learner.guarded_optimizer_step(None,None)
                    self.assertTrue(state['released']);self.assertFalse(packed._CPU_CACHE)
                    self.assertEqual(events[-3:],['attention_exit','memory','step'])
                with self.assertRaisesRegex(ValueError,'CPU injected'):
                    with learner.storage_scope(None,{'whole_CPU_cache_enabled':True}):
                        learner.configure_policy_factory('qat_bf16_recomputed_policy_v25');learner.factory.init_policy(None,None)
                        packed._current_layer(0,0);raise ValueError('CPU injected')
            after=(packed._current_layer,packed.cache_readout,packed.CPU_LIMIT_BYTES,packed._CPU_CACHE,packed._GPU_CACHE,packed._METRICS)
            self.assertTrue(all(a is b for a,b in zip(saved,after)));self.assertIsNone(learner._PROFILE_SCOPE)
        finally:
            learner.factory=original_factory;torch.use_deterministic_algorithms(flags[0],warn_only=flags[1])
            if workspace is None:os.environ.pop('CUBLAS_WORKSPACE_CONFIG',None)
            else:os.environ['CUBLAS_WORKSPACE_CONFIG']=workspace

    def test_fresh_cpu_child_reads_new_five_bindings_without_aliases(self):
        code="""import sys,json
from pathlib import Path
sys.path[:0]=sys.argv[1:3]
import native_V6_short_CPU_cache_source_compatibility_v2 as profile
import resum_grpo_training_native_value_v6_short_CPU_cache_v2 as learner
import launch_resum_native_K6_update_parent_v6 as update
import resum_native_K6_restore_only_v4 as restore
import launch_resum_native_K6_restore_parent_v5 as parent
import torch
assert learner.profile is profile and update.profile is profile and restore.profile is profile and parent.profile is profile
assert restore.learner is learner and parent.worker is restore and parent.update is update
assert update.LEARNER==Path(learner.__file__) and parent.WORKER==Path(restore.__file__)
assert learner.storage_scope.__wrapped__.__globals__ is learner.__dict__
assert restore.run.__globals__ is restore.__dict__ and parent.validate_manifest_without_writing.__globals__ is parent.__dict__
assert profile.PACKET.name=='resum_V6_earned_current_geometry_v1_CPU_candidate.json'
assert not torch.cuda.is_initialized()
print(json.dumps({'status':'CPU_fresh_binding_pass','CUDA_initialized':False}))
"""
        result=subprocess.run([sys.executable,'-c',code,str(LAB/'adapters'),str(LAB/'orchestration')],
            env={**os.environ,'CUDA_VISIBLE_DEVICES':'','PYTHONDONTWRITEBYTECODE':'1','OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2'},
            capture_output=True,text=True,timeout=30)
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertEqual(json.loads(result.stdout),{'status':'CPU_fresh_binding_pass','CUDA_initialized':False})

    def test_new_parents_hold_without_actual_inputs_before_any_runtime(self):
        manifest,ready=update.build(SimpleNamespace(rollouts=None,provenance=None,execute=False))
        self.assertIsNone(manifest);self.assertFalse(ready['GPU_launch_performed'])
        manifest,ready=restore_parent.build(SimpleNamespace(update=None,execute=False))
        self.assertIsNone(manifest);self.assertFalse(ready['launch_admitted'])
        with self.assertRaises(FileNotFoundError):profile.qualification_gate({'path':str(LAB/'reports/UNCREATED_earned_current_geometry.json'),'sha256':'0'*64})


if __name__=='__main__':unittest.main(verbosity=2)
