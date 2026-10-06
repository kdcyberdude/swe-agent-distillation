"""Focused exact-order, true-model dimensions and bounded component checks."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB / 'adapters'), str(LAB / 'tests')]
import torch
import kv_accumulator_attention_component_v1 as probe
import gemma_kv_accumulator_attention_v1 as candidate
from test_gemma_kv_accumulator_attention_v1 import KVAccumulatorTests


class ComponentTests(unittest.TestCase):
    def test_every_KV_contribution_retains_exact_baseline_order(self):
        for case in probe.CONTRACT['cases']:
            self.assertEqual(probe.addition_order(case, False), probe.addition_order(case, True))
        global_order = probe.addition_order(probe.CONTRACT['cases'][0], True)[0]
        self.assertEqual(global_order[:4], [(31744, 4), (31744, 0), (30720, 4), (30720, 0)])
        self.assertFalse(torch.cuda.is_initialized())

    def test_actual_model_geometry_and_transfer_counts(self):
        config = probe.shared.read_json(probe.shared.BASE / 'config.json')['text_config']
        for case in probe.CONTRACT['cases'][:2]:
            global_attention = case['layer_type'] == 'full_attention'
            self.assertEqual(case['query_heads'], config['num_attention_heads'])
            self.assertEqual(case['kv_heads'], config['num_global_key_value_heads'] if global_attention else config['num_key_value_heads'])
            self.assertEqual(case['dimension'], config['global_head_dim'] if global_attention else config['head_dim'])
            self.assertEqual(case['window'], None if global_attention else config['sliding_window'])
            traffic = probe.transfer_model(case)
            shape = SimpleNamespace(shape=(1, case['query_heads'], case['length'], case['dimension']))
            kv = SimpleNamespace(shape=(1, case['kv_heads'], case['length'], case['dimension']))
            self.assertEqual(traffic['largest_accumulator_bytes'], candidate.accumulator_bytes(shape, kv, kv))
            self.assertEqual(traffic['largest_accumulator_bytes'], 128 * 1024**2)
            self.assertGreater(traffic['baseline_KV_D2H_bytes_from_exact_loop_shapes'], traffic['candidate_expected_KV_D2H_bytes'])
        self.assertEqual(probe.transfer_model(probe.CONTRACT['cases'][0])['baseline_KV_D2H_bytes_from_exact_loop_shapes'], int(16.5 * 1024**3))
        with patch.object(torch.cuda, 'mem_get_info', return_value=(640 * 1024**2 - 1, 32 * 1024**3)):
            self.assertFalse(candidate.can_accumulate(torch.device('cuda:0'), 128 * 1024**2))
        self.assertFalse(torch.cuda.is_initialized())

    def test_asymmetric_inputs_noncontiguous_strides_and_strict_comparison(self):
        case = {**probe.CONTRACT['cases'][2], 'length': 5, 'dimension': 8}
        values, gradient = probe.inputs(case, 32202)
        repeated, repeated_gradient = probe.inputs(case, 32202)
        self.assertTrue(all(torch.equal(left, right) for left, right in zip(values, repeated)))
        self.assertTrue(torch.equal(gradient, repeated_gradient))
        self.assertFalse(values[0].is_contiguous())
        self.assertFalse(torch.equal(values[1], values[2]))
        self.assertTrue(probe.strict_compare(gradient, repeated_gradient)['exact_equal'])
        repeated_gradient[0, 0, 0, 0] += 1
        self.assertEqual(probe.strict_compare(gradient, repeated_gradient)['changed_values'], 1)
        self.assertFalse(torch.cuda.is_initialized())


if __name__ == '__main__':
    unittest.main()
