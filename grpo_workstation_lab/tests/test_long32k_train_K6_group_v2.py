"""Exact actor2 owner and positive capacity guard; no live checks in dry mode."""
import copy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import tempfile
LAB=Path(__file__).resolve().parents[1];sys.path.insert(0,str(LAB/'orchestration'))
import launch_long32k_train_K6_group_parent_v2 as root
import long32k_train_K6_group_entry_v2 as entry

class Guard(unittest.TestCase):
    def test_exact_owner_and_reused_execution(self):
        owner=dict(zip(('main_pid','main_start_ticks','invocation_id'),root.OWNER))
        with patch.object(root.previous.actors,'selected_snapshot',return_value=(owner,{})):
            self.assertEqual(root.selected_snapshot({}),(owner,{}))
        with patch.object(root.previous.actors,'selected_snapshot',return_value=({**owner,'main_pid':0},{})):
            with self.assertRaises(RuntimeError):root.selected_snapshot({})
        self.assertEqual(root.main.__code__.co_code,root.previous.main.__code__.co_code)
        self.assertIs(root.main.__globals__['runtime_gate'],root.runtime_gate)
        self.assertEqual(root.build()[1]['required_original_actor_owner'],owner)
        m=root.build()[1]
        self.assertEqual(m['resource_request']['timeout_seconds'],12600)
        self.assertEqual(m['controller_deadline_seconds'],12500)
        self.assertEqual(m['remaining_actor_runtime_required_seconds'],12780)
        self.assertEqual(m['command'][3],str(Path(entry.__file__)))

    def test_capacity_result_and_full_owner_proof_required(self):
        owner={'main_pid':575127};caller={'main_pid':1}
        result={'status':'actual_warm_actor_balanced32768_capacity_pass','input_tokens':16384,'output_tokens':16384,
            'usage':{'prompt_tokens':16384,'completion_tokens':16384,'total_tokens':32768},'finish_reason':'length','optimizer_steps':0}
        proof={'kind':'actual_warm_actor_balanced32768_capacity_terminal_cleanup_v1','status':'pass',
            'original_caller_owner':caller,'original_actor_owner':owner,'actual_native_all3PP_join_verified':True,
            'caller_terminal_confirmed':True,'caller_cgroup_gone':True,'caller_lease_ended':True}
        root.check_capacity_receipt(result,proof,owner,caller)
        for key in ('actual_native_all3PP_join_verified','caller_terminal_confirmed','caller_cgroup_gone','caller_lease_ended'):
            with self.assertRaises(RuntimeError):root.check_capacity_receipt(result,{**proof,key:False},owner,caller)
        bad=copy.deepcopy(result);bad['usage']['completion_tokens']=0
        with self.assertRaises(RuntimeError):root.check_capacity_receipt(bad,proof,owner,caller)

    def test_fixed_cap_and_durable_actual_wall(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)
            with patch.object(entry.frozen._original,'run_bounded',return_value=0) as launch:
                self.assertEqual(entry.run_fixed_attempt(['unchanged'],path,1800,{}),0)
                launch.assert_called_once_with(['unchanged'],path,1800,{})
            self.assertEqual(entry.load(path/'collection_effective_attempt_bound_v2.json')['effective_runner_timeout_seconds'],1800)
            self.assertGreaterEqual(entry.load(path/'collection_actual_runner_wall_v2.json')['actual_runner_wall_seconds'],0)
        with patch.object(entry.frozen._original,'run_bounded') as launch:
            with self.assertRaises(RuntimeError):entry.run_fixed_attempt([],Path('/unused'),1799,{})
            launch.assert_not_called()
        self.assertIn(12500,entry.main.__code__.co_consts)
        self.assertIn(1940,entry.main.__code__.co_consts)

if __name__=='__main__':unittest.main()
