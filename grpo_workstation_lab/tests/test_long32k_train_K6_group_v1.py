"""Fixed actual TRAIN role/controls and six-attempt failure denominator; CPU only."""
import copy
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
LAB=Path(__file__).resolve().parents[1];sys.path[:0]=[str(LAB/'adapters'),str(LAB/'orchestration')]
import launch_long32k_train_K6_group_parent_v1 as parent
import long32k_train_K6_group_entry_v1 as entry

class Group(unittest.TestCase):
    def test_six_fresh_neutral_train_attempts(self):
        candidate,m,pins=parent.build();rows=m['episodes']
        self.assertEqual([x['seed'] for x in rows],list(parent.capture.SEEDS))
        self.assertEqual(len({x['argv'][x['argv'].index('--output-dir')+1] for x in rows}),6)
        self.assertEqual(m['task_partition'],'train');self.assertEqual(m['legacy_task_partition'],'development_excluded')
        self.assertEqual(m['resource_request']['timeout_seconds'],11400);self.assertEqual(m['episode_timeout_seconds'],1800)
        self.assertEqual((m['resource_request']['host_ram_peak_gib_estimate'],m['resource_request']['docker_slots']),(12,1))
        self.assertFalse(m['optimizer_admission']);self.assertFalse(m['canonical_matched_policy_qualified'])
        with patch.dict(os.environ,{'GRPO_LAB_K6_EXPECTED_BASE_URL':parent.capture.BASE_URL}):
            for row in rows:parent.capture.bind(row['argv'])
            bad=list(rows[0]['argv']);bad[bad.index('--instance')+1]='fastapi_14349'
            with self.assertRaises(ValueError):parent.capture.bind(bad)
            bad=list(rows[0]['argv']);bad[bad.index('--seed')+1]=str(parent.capture.SEEDS[1])
            with self.assertRaises(ValueError):parent.capture.bind(bad)
        self.assertEqual(entry.join.__code__.co_code,entry._original.join.__code__.co_code)
        self.assertIs(entry.service_gate.__globals__['actor'],parent.actors.actor)
        self.assertIn('grpo_workstation_lab/adapters/summary_fidelity_API_projection_v2.py',pins)
        self.assertIn('benchmarks/resum_task_splits.json',pins)

    def test_all_six_errors_unresolved_and_zero_compaction_retained(self):
        rows=[{'attempt_index':i,'seed':seed,'status':'complete','resolved':i%2==0,'actual_compactions':0}
            for i,seed in enumerate(parent.capture.SEEDS)]
        report=entry.terminal_group_result(rows,10)
        self.assertEqual(report['failure_attempts_including_unresolved'],3);self.assertEqual(report['actual_compactions'],0)
        self.assertEqual(report['planned_attempts'],6);self.assertEqual(report['status'],'six_terminal_attempts_complete_capture')
        rows[0]={'attempt_index':0,'seed':parent.capture.SEEDS[0],'status':'timeout'}
        report=entry.terminal_group_result(rows,10)
        self.assertEqual(report['failure_attempts_including_unresolved'],4)
        self.assertEqual(report['status'],'six_terminal_attempts_incomplete_capture');self.assertEqual(report['retry_count'],0)
        with self.assertRaises(RuntimeError):entry.terminal_group_result(rows[:5],10)
        bad=copy.deepcopy(rows);bad[1]['seed']=bad[0]['seed']
        with self.assertRaises(RuntimeError):entry.terminal_group_result(bad,10)

    def test_reused_raw_validator_and_bounded_runtime(self):
        self.assertIs(entry.previous._validate,entry.previous.previous._validate)
        self.assertIs(entry.projection.projected_incremental,entry.projection.previous.projected_incremental)
        owner={'main_pid':484296};amend={'kind':'owned_warm_actor_runtime_only_amendment_v1','original_owner':owner,
            'same_actual_owner_verified':True,'unchanged_GPU_model_math_and_sampling':True,'unchanged_memory_limits':True,
            'original_user_deadline_changed':False,'original_manifest_timeout_seconds':7200,
            'effective_actual_runtime_max_seconds':21600}
        self.assertEqual(parent.runtime.runtime_guard(21600*1000000,1000000,1000000,7200,amend,owner),21600)
        with self.assertRaises(RuntimeError):parent.runtime.runtime_guard(21600*1000000,1000000,10022*1000000,7200,amend,owner)
        import torch
        self.assertFalse(torch.cuda.is_initialized())

if __name__=='__main__':unittest.main()
