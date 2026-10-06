"""CPU schedule coverage, real objective coefficients, and precision scope guards."""

import json
from pathlib import Path
import sys
from types import FunctionType, SimpleNamespace
import unittest
from unittest.mock import patch

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / 'adapters'))
import qat_recomputed_serial_update_v10 as serial10
import qat_recomputed_serial_update_v11 as serial11
import k6_restore_only_v11 as restore11
from qat_bf16_reduction_scope_v1 import full_precision_bf16_reduction


def rollouts(counts):
    result = []
    for index, count in enumerate(counts):
        segments = [serial11.old.resum.Segment((0, 1+index%3, 1+(index+segment)%3, 1+(index+2*segment)%3), (False, True, True, True),
            (None, -1.5, -1.5, -1.5), segment//2) for segment in range(count)]
        result.append(serial11.old.resum.Rollout('task', str(index), 'base', 'qat', 'quantized',
            'capture', 'a'*64, float(index not in (1, 3)), 'grader:actual', tuple(segments)))
    return result


class Parallel11Tests(unittest.TestCase):
    def test_actual_140_segment_shape_has_unique_coverage_and_four_tail_pads(self):
        proof = json.loads((LAB / 'reports/actual_genuine_K6_recovery_preparation_v1.json').read_text())
        group = rollouts([episode['segment_count'] for episode in proof['episodes']])
        advantages = serial11.old.resum.rollout_advantages(group)
        schedules = [serial11.parallel_segment_schedule(group, advantages, rank=rank, world_size=6) for rank in range(6)]
        self.assertEqual([len(schedule) for schedule in schedules], [24]*6)
        flat = [(r, s, advantages[(r.task_id, r.rollout_id)]) for r in group for s in r.segments]
        observed = []
        for rank, schedule in enumerate(schedules):
            for iteration, (rollout, segment, advantage, real) in enumerate(schedule):
                if real:
                    original = flat[iteration*6+rank]
                    self.assertIs(rollout, original[0])
                    self.assertIs(segment, original[1])
                    self.assertEqual(advantage, original[2])
                    observed.append(id(segment))
                else:
                    self.assertEqual(iteration, 23)
                    self.assertEqual(len(segment.input_ids), 2)
                    self.assertEqual(advantage, 0.)
        self.assertEqual(len(observed), 140)
        self.assertEqual(len(set(observed)), 140)
        self.assertEqual(sum(not row[3] for schedule in schedules for row in schedule), 4)

    def test_existing_loss_times_six_and_FSDP_average_preserve_objective_gradient(self):
        import torch
        class Toy(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.theta = torch.nn.Parameter(torch.tensor(.01))
                self.lm_head = torch.nn.Linear(2, 4, bias=False)
                with torch.no_grad():
                    self.lm_head.weight.copy_(torch.tensor([[.2, -.1], [.1, .4], [-.3, .2], [.4, .1]]))
                self.lm_head.weight.requires_grad_(False)
                self.config = SimpleNamespace(final_logit_softcapping=None)
            def forward(self, ids):
                return torch.stack((ids.float()*self.theta, torch.ones_like(ids)*self.theta), dim=-1)
        group = rollouts([3, 2, 1, 4, 2, 1])
        advantages = serial11.old.resum.rollout_advantages(group)
        reference = Toy()
        expected = sum(serial11.old.episode_segment_loss(reference, r, s,
            advantages[(r.task_id, r.rollout_id)], 'cpu') for r in group for s in r.segments)
        expected.backward()
        gradients, values = [], []
        for rank in range(6):
            policy = Toy()
            schedule = serial11.parallel_segment_schedule(group, advantages, rank=rank, world_size=6)
            local_values = []
            for r, segment, advantage, real in schedule:
                scalar = serial11.backward_segment(policy, r, segment, advantage, 'cpu')
                if real:
                    local_values.append(scalar)
            gradients.append(policy.theta.grad)
            values.extend(local_values)
        torch.testing.assert_close(sum(gradients)/6, reference.theta.grad, rtol=2e-6, atol=2e-7)
        self.assertAlmostEqual(sum(values), expected.item(), places=6)
        self.assertGreater(abs(reference.theta.grad.item()), 1e-6)

    def test_update_and_restore_scope_false_and_restore_nested_exception_state(self):
        import torch
        original = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
        def fault(*args, **kwargs):
            self.assertFalse(torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction)
            raise RuntimeError('injected body fault')
        try:
            for initial in (False, True):
                torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = initial
                with full_precision_bf16_reduction():
                    with self.assertRaisesRegex(RuntimeError, 'injected body fault'):
                        with full_precision_bf16_reduction():
                            fault()
                    self.assertFalse(torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction)
                self.assertEqual(torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction, initial)
                for module, target, call in ((serial11, '_bound_update', serial11.update),
                                             (restore11, '_bound_run', restore11.run)):
                    with patch.object(module, target, fault), self.assertRaisesRegex(RuntimeError, 'injected body fault'):
                        call(None)
                    self.assertEqual(torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction, initial)
        finally:
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = original
        self.assertFalse(torch.cuda.is_initialized())

    def test_actual_core_globals_gate_and_restore_imports_are_bound_to11(self):
        self.assertIs(serial11._update.__code__, serial10._update.__code__)
        self.assertIs(serial11._update.__globals__, serial11.__dict__)
        self.assertIs(serial11._bound_update.__globals__, serial11.__dict__)
        self.assertIs(serial11.serialized_segment_schedule, serial11.parallel_segment_schedule)
        self.assertIs(serial11.factory, serial10.factory)
        self.assertIs(serial11.audit_rollout_parity.__code__, serial10.audit_rollout_parity.__code__)
        self.assertIs(serial11.backward_segment.__code__, serial10.backward_segment.__code__)
        self.assertEqual(restore11.SOURCE_RECORD, serial11.SOURCE_RECORD)
        for function in (restore11.preflight, restore11._bound_run):
            self.assertIn('qat_recomputed_serial_update_v11', function.__code__.co_names)
            self.assertNotIn('qat_recomputed_serial_update_v10', function.__code__.co_names)
        self.assertFalse(serial11.CONTRACT['bf16_reduced_precision_reduction'])


if __name__ == '__main__':
    unittest.main()
