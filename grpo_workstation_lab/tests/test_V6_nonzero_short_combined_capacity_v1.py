"""Focused CPU guards for the bounded current-state witness; no actual GPU proof."""
import ast
import copy
import hashlib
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
import V6_nonzero_short_combined_capacity_comparison_v1 as comparison
import V6_nonzero_short_combined_capacity_worker_v1 as worker
import launch_V6_nonzero_short_combined_capacity_parent_v1 as parent


class CapacityTests(unittest.TestCase):
    def setUp(self):
        self.assertEqual(os.environ.get('CUDA_VISIBLE_DEVICES'),'');self.assertFalse(torch.cuda.is_initialized())

    def tearDown(self):self.assertFalse(torch.cuda.is_initialized())

    def fixture(self):
        Segment,Rollout=comparison.learner.old.resum.Segment,comparison.learner.old.resum.Rollout
        flat=[]
        for index in range(24):
            rank,ordinal=index%6,index//6
            length=(40,40,30,25)[ordinal];actions=(8,6,10,1)[ordinal] if rank%2 else (10,6,8,1)[ordinal]
            mask=(False,)*(length-actions)+(True,)*actions
            flat.append(Segment(tuple(range(length)),mask,tuple(-1. if active else None for active in mask),ordinal//2))
        rollouts=[Rollout('CPU_task','CPU_rollout%d'%rank,'native-p2','CPU_base','quantized','1'*64,'2'*64,
            float(rank%2),'CPU_grader',tuple(flat[rank*4:(rank+1)*4])) for rank in range(6)]
        advantages={(r.task_id,r.rollout_id):(-1. if index%2 else 1.) for index,r in enumerate(rollouts)}
        return rollouts,advantages

    def test_original_rank_geometry_ties_dedup_pad_and_no_outcome_selection(self):
        rollouts,advantages=self.fixture();keys=comparison.selected_keys({'rollouts':rollouts,'advantages':advantages})
        self.assertEqual(len(keys),9)
        for rank in range(6):
            original=comparison.learner.serialized_segment_schedule(rollouts,advantages,rank=rank,world_size=6)
            selected=comparison.selected_schedule(rollouts,advantages,rank)
            self.assertEqual(len(selected),2);self.assertIs(selected[0][1],original[0][1])
            if rank%2:self.assertIs(selected[1][1],original[2][1])
            else:self.assertFalse(selected[1][3]);self.assertEqual(selected[1][2],0.);self.assertIsNone(comparison.learner.call_key(selected[1][0],selected[1][1]))
        self.assertEqual(keys,comparison.selected_keys({'rollouts':rollouts,'advantages':{key:-value for key,value in advantages.items()}}))

    def test_partial_core_and_current_loader_AST_only_declared_changes(self):
        expected=copy.deepcopy(comparison.partial._tree);expected.body[0].name='_capacity_backward'
        for node in ast.walk(expected):
            if isinstance(node,ast.Import):
                for alias in node.names:
                    if alias.name=='resum_grpo_training_native_value_v4':alias.name='resum_grpo_training_native_value_v6'
            if isinstance(node,ast.Dict):
                for index,key in enumerate(node.keys):
                    if isinstance(key,ast.Constant) and key.value=='checkpoint_updates_completed':node.values[index]=ast.parse("inputs['checkpoint_metadata']['updates_completed']",mode='eval').body
        self.assertEqual(ast.dump(expected,include_attributes=False),ast.dump(comparison._partial_tree,include_attributes=False))
        expected=copy.deepcopy(worker._capacity_worker_source._load);expected.name='load_current_checkpoint'
        for node in ast.walk(expected):
            if isinstance(node,ast.Compare) and ast.unparse(node)=="set(actual_state['optimizer_step_values']) == {1.0}":node.comparators[0]=ast.parse("{float(metadata['updates_completed'])}",mode='eval').body
        self.assertEqual(ast.dump(expected,include_attributes=False),ast.dump(worker._load_tree,include_attributes=False))
        self.assertIs(comparison._storage_branch.__globals__['original'].run_branch,comparison.partial_baseline_branch)

    def prepared_fixture(self,tmp,policy='native-p2',iteration=3,count=2,reward=0.):
        learner=comparison.learner;path=Path(tmp)/'prepared.json';base=worker.profile.adapter.BASE_SHA
        path.write_text(json.dumps([{'policy_version':policy,'policy_checkpoint':'1'*64,'base_checkpoint_sha256':base}]))
        metadata={'policy_version':'native-p2','adapter_sha256':'1'*64,'updates_completed':count,'contract':learner.CONTRACT,
            'source_sha256':json.loads(learner.SOURCE_RECORD.read_text())['source_sha256']}
        group={'manifest_sha256':'2'*64};manifest={'partition':'train','iteration':iteration}
        rollouts=[SimpleNamespace(task_id='CPU_task',rollout_id='CPU_rollout',reward=reward)]
        return path,metadata,group,manifest,rollouts

    def test_p2_cannot_use_p1_group2_native_proof_or_infer_count_from_iteration(self):
        learner=comparison.learner
        with tempfile.TemporaryDirectory() as tmp:
            for policy,iteration,count in (('native-p1',2,2),('native-p2',3,1),('native-p2',4,2)):
                path,metadata,group,manifest,rollouts=self.prepared_fixture(tmp,policy,iteration,count)
                with patch.object(learner,'verify_preparation',return_value={'source_model_sha256':worker.profile.adapter.BASE_SHA,'complete_group_binding':{'path':'fixture','sha256':'2'*64}}),patch.object(learner,'validate_rollouts',return_value=rollouts),patch.object(learner,'checked_link',side_effect=[group,manifest]),patch.object(learner,'verify_resume',return_value=metadata),patch.object(learner,'verify_native_values',side_effect=AssertionError('cannot use wrong current density')):
                    with self.assertRaises(ValueError):comparison.prepare(path,path,path,Path(tmp))

    def test_zero_variance_group_skips_without_native_or_GPU_qualification(self):
        learner=comparison.learner
        with tempfile.TemporaryDirectory() as tmp:
            path,metadata,group,manifest,rollouts=self.prepared_fixture(tmp)
            with patch.object(learner,'verify_preparation',return_value={'source_model_sha256':worker.profile.adapter.BASE_SHA,'complete_group_binding':{'path':'fixture','sha256':'2'*64}}),patch.object(learner,'validate_rollouts',return_value=rollouts),patch.object(learner,'checked_link',side_effect=[group,manifest]),patch.object(learner,'verify_resume',return_value=metadata),patch.object(learner,'verify_native_values',side_effect=AssertionError('zero variance does not qualify')):
                self.assertTrue(comparison.prepare(path,path,path,Path(tmp))['zero_variance'])

    def test_collective_memory_numeric_boundary_and_one_byte_refusal(self):
        extra=6*worker.profile.FULL_CPU_BYTES;peak=160*2**30-extra;available=extra+32*2**30
        gate=lambda a,b:comparison.storage.memory_gate(a,b,160*2**30,32*2**30)['whole_CPU_cache_memory_eligible']
        self.assertTrue(gate(peak,available));self.assertFalse(gate(peak+1,available));self.assertFalse(gate(peak,available-1))

    def test_real_p2_export_all60_nonzero_CPU_bytes_not_runtime_qualification(self):
        from safetensors.torch import load_file
        directory=LAB/'experiments/RESUMNATIVEK6UPDATE2/updated';metadata=json.loads((directory/'training_state.json').read_text())
        self.assertEqual(metadata['updates_completed'],2);self.assertEqual(metadata['policy_version'],'native-p2')
        state=load_file(directory/'adapter_model.safetensors');policy=SimpleNamespace(text_model=SimpleNamespace(layers=[None]*60))
        with patch.object(worker.learner.old.resum,'adapter_state',return_value=state):
            result=worker.actual_adapter_proof(policy,metadata)
            self.assertEqual(result['actual_resident_adapter_sha256'],metadata['adapter_sha256'])
            self.assertEqual(len(result['exact_selected_B_nonzero_elements']),110)
            name=next(iter(result['exact_selected_B_nonzero_elements']));saved=state[name];state[name]=torch.zeros_like(saved)
            with self.assertRaises(ValueError):worker.actual_adapter_proof(policy,metadata)
            state[name]=saved

    def test_exact_reset_keeps_two_step_AdamW_and_restores_CPU_rng(self):
        policy=torch.nn.Linear(2,2);optimizer=torch.optim.AdamW(policy.parameters(),lr=1e-5)
        for _ in range(2):optimizer.zero_grad();policy(torch.ones(1,2)).sum().backward();optimizer.step()
        saved=worker.state_summary(optimizer.state_dict());cpu_rng=torch.get_rng_state().clone();cuda_rng=torch.tensor([1,2],dtype=torch.uint8)
        torch.rand(3)
        with patch.object(torch.cuda,'set_rng_state'),patch.object(torch.cuda,'get_rng_state',return_value=cuda_rng):
            worker.reset_branch(policy,optimizer,torch.device('cpu'),cpu_rng,cuda_rng)
        self.assertTrue(torch.equal(torch.get_rng_state(),cpu_rng));self.assertEqual(worker.state_summary(optimizer.state_dict()),saved)
        self.assertTrue(all(parameter.grad is None for parameter in policy.parameters()))

    def test_missing_current_inputs_CPU_held_and_frozen493_unchanged(self):
        manifest,ready=parent.build(SimpleNamespace(update=None,execute=False))
        self.assertIsNone(manifest);self.assertFalse(ready['GPU_launch_performed'])
        packet=json.loads(worker.profile.PACKET.read_text())
        self.assertEqual(len(packet['source_sha256']),493)
        self.assertTrue(all(hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest for name,digest in packet['source_sha256'].items()))

    def test_raw_rows_cannot_replace_successful_terminal_and_final_memory_closure(self):
        with tempfile.TemporaryDirectory(dir=LAB/'reports') as tmp:
            directory=Path(tmp);manifest={'kind':worker.KIND,'unit':'CPU_CAPACITY_FIXTURE.service'}
            owner={'unit':manifest['unit'],'invocation_id':'CPU_INVOCATION','main_pid':123,'main_start_ticks':456}
            path=directory/'manifest.json';path.write_text(json.dumps(manifest))
            (directory/'parent_owned_v1.json').write_text(json.dumps(owner))
            closed={'kind':'ROOT_V6_nonzero_short_combined_capacity_terminal_v1','status':'pass',
                'current_boot_id':worker.profile.current_boot(),'manifest_sha256':parent.p.sha(path),
                **owner,'natural_terminal':True,'all_child_return_codes_zero':True,'exact_original_lease_closed':True,
                'actual_unit_memory_peak_bytes':150*2**30,'actual_cgroup_memory_max_bytes':192*2**30}
            terminal=directory/'terminal.json'
            with patch.object(worker,'source_gate'):
                with self.assertRaises(FileNotFoundError):parent.verify_actual_capacity(path,{'path':str(terminal),'sha256':'0'*64})
                for key,value in (('natural_terminal',False),('all_child_return_codes_zero',False),
                    ('exact_original_lease_closed',False),('invocation_id','WRONG'),
                    ('actual_unit_memory_peak_bytes',160*2**30+1),('actual_unit_memory_peak_bytes',0)):
                    terminal.write_text(json.dumps({**closed,key:value}))
                    with self.assertRaisesRegex(RuntimeError,'successful owned unit terminal'):
                        parent.verify_actual_capacity(path,parent.link(terminal))

    def test_failed_GPU_child_cannot_publish_owner_live_peak_closure(self):
        with tempfile.TemporaryDirectory(dir=LAB/'reports') as tmp:
            directory=Path(tmp);path=directory/'manifest.json'
            manifest={'unit':'CPU_CAPACITY_FIXTURE.service','coordinator_command':['CPU_FIXTURE'],
                'capacity_worker_command':['CPU_FORBIDDEN_GPU_CHILD'],'resource_request':{'timeout_seconds':1800}}
            path.write_text(json.dumps(manifest));owner={'main_pid':os.getpid(),'invocation_id':'CPU_FIXTURE',
                'control_group':Path('/proc/self/cgroup').read_text().strip().partition('0::')[2]}
            (directory/'parent_owned_v1.json').write_text(json.dumps(owner))
            (directory/'parent_admission_v1.json').write_text(json.dumps({'root_authorized_once':True,'manifest_sha256':parent.p.sha(path)}))
            with (patch.object(worker,'preflight'),patch.object(parent.c.p,'identity'),patch.dict(os.environ,{'INVOCATION_ID':'CPU_FIXTURE'}),
                patch.object(parent.subprocess,'run',return_value=SimpleNamespace(returncode=1)) as launch):
                with self.assertRaisesRegex(RuntimeError,'torchrun failed'):parent.coordinator(path)
                launch.assert_called_once()
            self.assertFalse((directory/'capacity_pre_retirement_closure_v1.json').exists())
            self.assertEqual(json.loads((directory/'capacity_coordinator_failure_v1.json').read_text())['status'],'failure')


if __name__=='__main__':unittest.main(verbosity=2)
