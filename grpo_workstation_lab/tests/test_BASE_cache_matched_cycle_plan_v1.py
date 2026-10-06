"""CPU checks for the plan boundary and unchanged one-step/restore helpers."""
import ast
import copy
import inspect
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB / 'orchestration'), str(LAB / 'adapters'), str(LAB / 'tests')]
import plan_BASE_cache_matched_cycle_v1 as staged
import resum_grpo_training_native_value_v4 as learner
import qat_native_marlin_BASE_full_worker_v1 as full
from test_exact_prefix_surrogate_backend_CPU_v1 import CausalToy


class MatchedCyclePlanChecks(unittest.TestCase):
    def tearDown(self): self.assertFalse(torch.cuda.is_initialized())

    def test_verified_frozen_plan_has_no_runtime_admission_or_historical_state_claim(self):
        plan = staged.build_plan('RESUMBASECYCLECPU')
        self.assertTrue(plan['runtime_implemented']); self.assertTrue(plan['runtime_staged_separately_not_admitted_by_this_plan'])
        self.assertFalse(plan['launch_admitted'])
        self.assertFalse(plan['actual_training_group_consumption']); self.assertFalse(plan['end_to_end_half_elapsed_verified'])
        self.assertEqual(plan['comparison']['historical_training_before_adapter_checksum'], 'UNOBSERVED')
        self.assertEqual(plan['captured_workload']['calls'], 144)
        self.assertEqual(plan['captured_workload']['macro_rounds_per_rank'], 24)
        self.assertEqual(len(plan['runtime_structure']['phases']), 4)
        self.assertEqual(plan['source_prerequisite']['full_packet']['sha256'], staged.FULL_SHA)
        tree = ast.parse(Path(staged.__file__).read_text())
        calls = [ast.unparse(node.func) for node in ast.walk(tree) if isinstance(node, ast.Call)]
        self.assertFalse(any(name in calls for name in ('optimizer.step', 'subprocess.run', 'c.launch_owned', 'torch.cuda.set_device')))
        with self.assertRaisesRegex(ValueError, 'Separate diagnostic'): staged.build_plan('RESUMNATIVEK6UPDATE2')
        with patch.object(Path, 'exists', return_value=True):
            with self.assertRaisesRegex(ValueError, 'Create-only'): staged.build_plan('RESUMBASECYCLECPU')

    def test_GPU_type_cost_uses_exact_six_devices_and_actual_whole_wall(self):
        hardware = json.loads((LAB / 'inventory/hardware.json').read_text())
        costs = staged.gpu_cost(hardware, 7200.)
        self.assertEqual(costs['NVIDIA GeForce RTX 5090']['device_count'], 3)
        self.assertEqual(costs['NVIDIA GeForce RTX 4090']['reserved_device_seconds'], 21600.)
        self.assertEqual(sum(row['reserved_device_hours'] for row in costs.values()), 12.)
        bad = copy.deepcopy(hardware); bad['gpus'][1]['index'] = 0
        with self.assertRaisesRegex(ValueError, 'six physical'): staged.gpu_cost(bad, 1.)
        for seconds in (0., -1., float('nan'), float('inf')):
            with self.assertRaisesRegex(ValueError, 'Positive finite'): staged.gpu_cost(hardware, seconds)

    def test_unchanged_guard_rejects_missing_coverage_and_second_step(self):
        self.assertIs(learner.guarded_optimizer_step.__globals__, learner.__dict__)
        calls = [ast.unparse(node.func) for node in ast.walk(ast.parse(inspect.getsource(learner.guarded_optimizer_step)))
            if isinstance(node, ast.Call)]
        self.assertEqual(calls.count('optimizer.step'), 1)
        self.assertNotIn('require_execution_admission', calls)
        policy = CausalToy()
        with torch.no_grad(): policy.adapter.zero_()
        optimizer = torch.optim.AdamW([policy.adapter], lr=1e-5)
        policy.adapter.grad = torch.ones_like(policy.adapter)
        def state(actual): return {'CPU_fixture_lora_B': actual.adapter.detach().to(torch.bfloat16)}
        initial = learner.adapter_checksum(state(policy))
        all_keys = [[f'CPU_fixture_call{rank*2+i}' for i in range(2)] for rank in range(6)]
        actual_gather = [row[:] for row in all_keys]
        def gather(output, local):
            self.assertEqual(local, all_keys[0]); output[:] = actual_gather
        with (patch.object(learner.old.resum, 'adapter_state', side_effect=state),
            patch.object(learner, '_ADAPTER_BEFORE', initial), patch.object(learner, '_OPTIMIZER_STEPS', 0),
            patch.object(learner, '_ACCUMULATED', set(all_keys[0])),
            patch.object(learner, '_NATIVE_VALUES', {key: [] for row in all_keys for key in row}),
            patch.object(learner.dist, 'get_world_size', return_value=6),
            patch.object(learner.dist, 'all_gather_object', side_effect=gather)):
            actual_gather[5] = actual_gather[5][:1]
            with self.assertRaisesRegex(RuntimeError, 'complete-group'): learner.guarded_optimizer_step(policy, optimizer)
            self.assertFalse(optimizer.state); actual_gather[5] = all_keys[5]
            learner.guarded_optimizer_step(policy, optimizer)
            self.assertEqual(learner._OPTIMIZER_STEPS, 1)
            self.assertNotEqual(learner.adapter_checksum(state(policy)), initial)
            self.assertEqual(set(full.state_summary(optimizer.state_dict())['optimizer_step_values']), {1.})
            with self.assertRaisesRegex(RuntimeError, 'Exactly one'): learner.guarded_optimizer_step(policy, optimizer)

    def test_diagnostic_metadata_cannot_enter_unchanged_production_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / 'training_state.json').write_text(json.dumps({'kind': 'BASE_cache_matched_cycle_diagnostic_state_v1',
                'diagnostic_optimizer_updates': 1, 'diagnostic_captured_prepared_sha256': 'a'*64,
                'actual_training_group_consumption': False}))
            with self.assertRaises(ValueError):
                learner.verify_resume(path, 'diagnostic', 'a'*64, 'b'*64, 'c'*64)


if __name__ == '__main__': unittest.main(verbosity=2)
