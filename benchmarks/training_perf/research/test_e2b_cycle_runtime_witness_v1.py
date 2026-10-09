"""Targeted requested-versus-realized head guard; no model/CUDA/RPC work."""
import unittest

from e2b_cycle_runtime_witness_v1 import check_realized


class RuntimeHeadTests(unittest.TestCase):
    def test_requested_override_cannot_replace_realized_processor(self):
        fields = {'realized_head_dtype': 'torch.float32', 'realized_soft_cap': 30.,
            'realized_scale': 1., 'realized_logits_as_input': False,
            'top_hf_head_dtype': 'float32', 'text_hf_head_dtype': 'float32',
            'language_hf_head_dtype': 'float32', 'head_weight_dtype': 'torch.bfloat16',
            'head_weight_shape': [262144, 1536], 'classic_runner': True,
            'enforce_eager': True, 'async_scheduling': False, 'max_model_len': 32768}
        self.assertIs(check_realized(fields), fields)
        for key, bad in (('realized_head_dtype', 'torch.bfloat16'),
                         ('language_hf_head_dtype', None), ('realized_soft_cap', 0.),
                         ('async_scheduling', True), ('head_weight_shape', [262144, 5376])):
            with self.subTest(key=key), self.assertRaises(ValueError):
                check_realized({**fields, key: bad})


if __name__ == '__main__':
    unittest.main()
