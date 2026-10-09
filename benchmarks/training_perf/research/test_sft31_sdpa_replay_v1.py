"""CPU-only exact layout restoration and raw-versus-numerical distinction."""
import unittest

import torch

from sft31_sdpa_replay_v1 import restore_layout, difference


class Tests(unittest.TestCase):
    def test_live_transposed_stride_and_nonzero_offset_restoration(self):
        original = torch.arange(2 * 7 * 5, dtype=torch.float32).to(torch.bfloat16).reshape(1, 7, 2, 5)
        for value in (original.transpose(1, 2), original[:, 2:].transpose(1, 2)):
            layout = {'shape': list(value.shape), 'stride': list(value.stride()),
                'storage_offset': value.storage_offset()}
            restored = restore_layout(torch, value.contiguous(), layout, 'cpu')
            self.assertTrue(torch.equal(value, restored))
            self.assertEqual(restored.stride(), value.stride())
            self.assertEqual(restored.storage_offset(), value.storage_offset())

    def test_BF16_inequality_is_diagnostic_without_accuracy_gate(self):
        a = torch.tensor([1., .5], dtype=torch.bfloat16)
        b = a.clone(); b[0] += 2 ** -7
        result = difference(torch, b, a)
        self.assertEqual(result['raw_unequal_elements'], 1)
        self.assertFalse(result['accuracy_or_quality_gate'])
        self.assertGreater(result['relative_l2'], 0)


if __name__ == '__main__': unittest.main()
