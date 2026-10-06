"""CPU layout/guard checks; mocked native operation is not GPU evidence."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'adapters'))
import actor93_attention_cast_component_v1 as component
import torch


class FocusedChecks(unittest.TestCase):
    def test_source_shapes_and_no_policy_claim(self):
        self.assertEqual([case['head_dim'] for case in component.CASES], [256, 256, 512, 512])
        self.assertEqual(component.CASES[-1]['kv_tokens'], 32768)
        self.assertFalse(component.CONTRACT['actual_actor_input'])
        self.assertFalse(component.CONTRACT['policy_numerical_qualified'])
        self.assertFalse(torch.cuda.is_initialized())

    def test_native_CPU_metadata_window_block_and_decode_buffers(self):
        case = {'query_tokens': 1, 'kv_tokens': 35, 'head_dim': 8, 'kv_heads': 4, 'window': 16}
        q, k, v = component.synthetic_inputs(case)
        self.assertTrue(torch.equal(q, component.synthetic_inputs(case)[0]))
        captured = {}
        def mock(**kwargs):
            captured.update(kwargs); kwargs['out'].zero_()
        component.native_forward(case, q, k, v, segmented=True, operation=mock)
        self.assertEqual(captured['k'].shape, (2, 32, 4, 8))
        self.assertTrue(torch.equal(captured['k'].reshape(-1, 4, 8)[:35], k))
        self.assertEqual(captured['window_size'], (15, 0))
        self.assertEqual(captured['cu_seqlens_q'].tolist(), [0, 1])
        self.assertEqual(captured['seqused_k'].tolist(), [35])
        self.assertEqual(captured['block_table'].tolist(), [[0, 1]])
        self.assertEqual(captured['softmax_segm_output'].shape, (32, 32, 16, 8))
        self.assertEqual(captured['softmax_scale'], 1.0)
        self.assertFalse(captured['use_td'])
        self.assertFalse(torch.cuda.is_initialized())

    def test_preflight_rejects_changed_contract_before_cuda(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'manifest.json'
            path.write_text(json.dumps({'id': component.IDENT, 'unit': component.UNIT, 'component_contract': {}}))
            with self.assertRaisesRegex(RuntimeError, 'Exact synthetic component'):
                component.preflight(path)
        self.assertFalse(torch.cuda.is_initialized())


if __name__ == '__main__': unittest.main()
