"""CPU mathematical contract: causal512 band, key tails and GQA head sum."""
import unittest
import torch
from e2b_packed_kv_grad_resume_20261008 import packed_gradient


class BandContract(unittest.TestCase):
    def test_original_transposed_contractions_and_head_boundary(self):
        torch.set_num_threads(2)
        generator = torch.Generator().manual_seed(51831)
        for tokens in (1, 63, 64, 65, 511, 512, 513, 575, 577):
            with self.subTest(tokens=tokens):
                q = torch.randn((2, tokens, 4), generator=generator, dtype=torch.float64)
                matrix = torch.randn((2, tokens, tokens), generator=generator, dtype=torch.float64)
                rows = torch.arange(tokens)[:, None]; cols = torch.arange(tokens)[None]
                matrix.masked_fill_((cols > rows) | (cols <= rows - 512), 0)
                for operation in ('dK', 'dV'):
                    expected = ((q.transpose(-1, -2) @ matrix).transpose(-1, -2)
                                if operation == 'dK' else matrix.transpose(-1, -2) @ q)
                    actual = packed_gradient(matrix, q, operation=operation)
                    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
                    torch.testing.assert_close(actual.sum(0), expected.sum(0), rtol=1e-12, atol=1e-12)


if __name__ == '__main__':
    unittest.main(verbosity=2)
