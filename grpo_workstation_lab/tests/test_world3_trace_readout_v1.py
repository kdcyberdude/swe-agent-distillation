import copy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'adapters'))
import world3_trace_readout_v1 as candidate


def row(name, changed=0, first=0):
    return {'operation': name, 'changed_values': changed, 'captured_rows': 1394,
        'full_call_shapes': [[1, 1485, 8]], 'midpoint_call_shapes': [[1, 1394, 8]],
        'first_changed_token_position': first if changed else None,
        'mean_abs': .001 if changed else 0, 'max_abs': .01 if changed else 0}


def result():
    operations = []
    for name in candidate.LINEAR_NAMES:
        operations += [row('layer_00.'+name+'.input'), row('layer_00.'+name+'.output')]
    operations += [row('layer_00.attention.'+name+'.output') for name in ('q_norm', 'k_norm', 'v_norm')]
    return {'rank': 0, 'operations': operations, 'full_first_layer_prefix_tokens': 1394,
        'earliest_captured_divergence': None,
        'offload_forward_reference_errors': {name: {'max_abs': 0, 'mean_abs': 0, 'exact_equal': True}
                                             for name in ('full', 'midpoint')}}


class TraceReadoutControls(unittest.TestCase):
    def test_exact_input_and_changed_native_output_identifies_linear_boundary(self):
        receipt = result()
        index = next(i for i, item in enumerate(receipt['operations'])
                     if item['operation'] == 'layer_00.attention.k_proj.output')
        receipt['operations'][index] = row('layer_00.attention.k_proj.output', changed=5)
        actual = candidate.interpret_rank(receipt)
        self.assertTrue(actual['causal_operator_inference_admitted'])
        matches = actual['native_linear_exact_input_changed_output']
        self.assertEqual(len(matches), 1)
        self.assertEqual(matches[0]['operation'], 'layer_00.attention.k_proj')
        self.assertTrue(matches[0]['shared_input_exact'])
        self.assertTrue(matches[0]['call_shapes_differ'])
        receipt['operations'][index-1] = row('layer_00.attention.k_proj.input', changed=2)
        self.assertEqual(candidate.interpret_rank(receipt)['native_linear_exact_input_changed_output'], [])

    def test_attention_gap_remains_explicit_and_reference_mismatch_blocks_inference(self):
        receipt = result()
        index = next(i for i, item in enumerate(receipt['operations'])
                     if item['operation'] == 'layer_00.attention.o_proj.input')
        receipt['operations'][index] = row('layer_00.attention.o_proj.input', changed=7, first=1024)
        actual = candidate.interpret_rank(receipt)
        self.assertTrue(actual['normalized_QKV_exact_then_pre_o_projection_changed'])
        self.assertIn('Rotary', actual['uncaptured_interval_if_attention_candidate'])
        receipt['offload_forward_reference_errors']['full'] = {'max_abs': .125, 'mean_abs': .001, 'exact_equal': False}
        self.assertFalse(candidate.interpret_rank(receipt)['causal_operator_inference_admitted'])

    def test_incomplete_prefix_and_duplicate_operation_rejected(self):
        receipt = result()
        receipt['operations'][0]['captured_rows'] = 1
        with self.assertRaises(ValueError):
            candidate.interpret_rank(receipt)
        receipt = result()
        receipt['operations'].append(copy.deepcopy(receipt['operations'][0]))
        with self.assertRaises(ValueError):
            candidate.interpret_rank(receipt)


if __name__ == '__main__':
    unittest.main()
