from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'adapters'))
import natural17_operation_trace_v1 as candidate


class OperationTraceControls(unittest.TestCase):
    def test_chunk_offsets_tail_prefix_and_sample_rows(self):
        trace = candidate.OperationTrace(shared_length=11, positions=(0, 7, 8, 9, 10))
        full = torch.arange(13*4, dtype=torch.float32).reshape(1, 13, 4).to(torch.bfloat16)
        midpoint = full[:, :11].clone()
        midpoint[0, 9, 2] += 4
        for label, value in [('full', full), ('midpoint', midpoint)]:
            trace.begin(label)
            for chunk in value.split(8, dim=1):
                trace.receive('layer_00.mlp.up_proj.output', chunk)
                trace.receive('layer_01.mlp.up_proj.output', chunk)
        result = trace.compare()
        self.assertEqual(result[0]['full_call_shapes'], [[1, 8, 4], [1, 5, 4]])
        self.assertEqual(result[0]['midpoint_call_shapes'], [[1, 8, 4], [1, 3, 4]])
        self.assertEqual(result[0]['captured_rows'], 11)
        self.assertEqual(result[0]['changed_values'], 1)
        self.assertEqual(result[0]['first_changed_token_position'], 9)
        self.assertEqual(result[0]['max_abs'], 4)
        self.assertEqual(result[1]['captured_rows'], 5)
        self.assertEqual(result[1]['first_changed_row'], 3)
        self.assertEqual(result[1]['first_changed_token_position'], 9)
        self.assertTrue(all(not values for values in trace.values.values()))
        self.assertFalse(torch.cuda.is_initialized())

    def test_original_meta_topology_all_hooks_register_and_remove(self):
        policy = candidate.prior.factory.make_policy(candidate.prior.controls.BASE)
        old = list(policy.state_dict())
        trace = candidate.OperationTrace()
        hooks = candidate.install_hooks(policy, trace)
        self.assertGreater(len(hooks), 900)
        self.assertEqual(list(policy.state_dict()), old)
        self.assertTrue(all(p.is_meta for p in policy.parameters()))
        self.assertIs(policy.lm_head.weight, policy.text_model.embed_tokens.weight)
        for hook in hooks:
            hook.remove()
        self.assertFalse(any(module._forward_hooks for module in policy.modules()))
        self.assertFalse(torch.cuda.is_initialized())

    def test_pair_rejects_missing_phase_bad_geometry_and_nonfinite(self):
        trace = candidate.OperationTrace(shared_length=2, positions=(0, 1))
        with self.assertRaises(ValueError):
            trace.compare()
        with self.assertRaises(ValueError):
            trace.receive('x', torch.zeros(1, 2, 3))
        with self.assertRaises(ValueError):
            candidate.tensor_output(torch.zeros(2, 2, 3))
        with self.assertRaises(ValueError):
            candidate.difference_metrics(torch.zeros(1, 2, 3), torch.zeros(1, 2, 4))
        with self.assertRaises(ValueError):
            candidate.difference_metrics(torch.zeros(1, 2, 3), torch.full((1, 2, 3), float('nan')))
        self.assertFalse(torch.cuda.is_initialized())


if __name__ == '__main__':
    unittest.main()
