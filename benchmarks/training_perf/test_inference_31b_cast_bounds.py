import unittest

import torch
import torch.nn.functional as F

import inference_31b_cast_bounds as bounds
from inference_31b_norm_determinism import numerical_report


class CastBounds(unittest.TestCase):
    def check(self, actual, result):
        ideals, intervals = result
        for value, ideal, (low, high) in zip(actual, ideals, intervals, strict=True):
            self.assertTrue(numerical_report(value, ideal, low, high)['passed'])
            corrupted = value.clone()
            corrupted.flatten()[0] += 8
            self.assertFalse(numerical_report(corrupted, ideal, low, high)['passed'])

    def test_gelu_cancellation_tails_and_both_cast_paths(self):
        gate = torch.tensor([[-12., -6., -3., -1., -.01, 0., .01, 1., 3., 6., 12.]], dtype=torch.bfloat16)
        up = torch.tensor([[-2., 1., 3., -.5, 0., 1., 2., 3., -.25, 4., -1.]], dtype=torch.bfloat16)
        x = torch.cat((gate, up), -1)
        for g in (F.gelu(gate, approximate='tanh'), F.gelu(gate.float(), approximate='tanh')):
            self.check(((g*up).to(torch.bfloat16),), bounds.gelu(x))

    def test_interval_sign_and_zero(self):
        a = (torch.tensor([-2., 0.], dtype=torch.float64), torch.tensor([3., 0.], dtype=torch.float64))
        b = (torch.tensor([-4., -1.], dtype=torch.float64), torch.tensor([-1., 2.], dtype=torch.float64))
        low, high = bounds.mul(a, b)
        self.assertLessEqual(float(low[0]), -12.)
        self.assertGreaterEqual(float(high[0]), 8.)
        self.assertEqual(float(low[1]), 0.)
        self.assertEqual(float(high[1]), 0.)

    def test_composed_residual_and_partial_rope(self):
        def norm(x, w):
            y = x.float()*torch.rsqrt(x.float().square().mean(-1, keepdim=True)+1e-6)
            return y.to(torch.bfloat16) if w is None else y.to(torch.bfloat16)*w
        x = torch.tensor([[1., -2., .5, -.25]], dtype=torch.bfloat16)
        w = torch.tensor([1., -1., .5, 2.], dtype=torch.bfloat16)
        residual = -x
        scalar = torch.tensor([.75], dtype=torch.bfloat16)
        state = (norm(x, w)+residual)*scalar
        self.check((state, norm(state, w)), bounds.residual(x, residual, w, w, scalar))
        y = norm(x, w).view(1, 1, 4)
        cos = torch.tensor([[.5]], dtype=torch.bfloat16)
        sin = torch.tensor([[-.75]], dtype=torch.bfloat16)
        actual = torch.cat((y[..., :1]*cos.unsqueeze(-2)-y[..., 1:2]*sin.unsqueeze(-2),
                            y[..., 1:2]*cos.unsqueeze(-2)+y[..., :1]*sin.unsqueeze(-2), y[..., 2:]), -1)
        interval = bounds.rope(bounds.rms(bounds.exact(x.view(1, 1, 4)), w), cos, sin, 2)
        ideal = bounds.rope_ideal(bounds.rms_ideal(x.double().view(1, 1, 4), w), cos, sin, 2)
        self.check((actual,), ((ideal,), (interval,)))


if __name__ == '__main__':
    unittest.main()
