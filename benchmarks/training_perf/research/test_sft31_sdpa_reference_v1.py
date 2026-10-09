"""Small CPU checks for represented-input reference math and BF16 budgets."""
import unittest

import numpy as np

from sft31_sdpa_fp64_reference_v1 import metrics, rounding


class ReferenceTests(unittest.TestCase):
    def test_direct_ties_even_rounding(self):
        middle = 1 + 2 ** -8
        inputs = np.array([middle, np.nextafter(middle, np.inf), 1 + 3 * 2 ** -8,
                           -middle, 2 ** -134, 3 * 2 ** -134])
        rounded, bits, spacing = rounding(inputs)
        np.testing.assert_array_equal(rounded, [1, 1 + 2 ** -7, 1 + 2 ** -6, -1, 0, 2 ** -132])
        self.assertEqual(int(bits[-1]), 2)
        self.assertTrue(np.all(spacing > 0))

    def test_stable_softmax_derivative_matches_finite_difference(self):
        q = np.array([[.4, -.2], [.7, .3]])
        k = np.array([[.2, .9], [-.6, .1], [.8, -.4]])
        v = np.array([[.1, .5], [.4, -.3], [-.2, .8]])
        go = np.array([[.3, -.7], [.6, .2]])
        def forward(value):
            scores = value @ k.T
            p = np.exp(scores - scores.max(axis=1, keepdims=True))
            p /= p.sum(axis=1, keepdims=True)
            return p
        p = forward(q); dp = go @ v.T
        residual = dp - dp[np.arange(2), p.argmax(axis=1)][:, None]
        dq = (p * (residual - (p * residual).sum(axis=1, keepdims=True))) @ k
        for row in range(2):
            for dim in range(2):
                offset = np.zeros_like(q); offset[row, dim] = 1e-6
                finite = (np.sum((forward(q + offset) @ v) * go)
                          - np.sum((forward(q - offset) @ v) * go)) / 2e-6
                self.assertAlmostEqual(float(dq[row, dim]), float(finite), places=8)

    def test_error_gates_are_independent_from_raw_identity(self):
        reference = np.array([[[1., -.25, .125]]])
        policy = {'bf16_ulp_multiplier': 1.5, 'global_rms_allowance': 1e-6, 'row_rmse_multiplier': .0045}
        small = reference.copy(); small[0, 0, 2] += 2 ** -10
        passed, _, _ = metrics(reference, small, [1024], [0], policy)
        self.assertTrue(passed['element_budget_pass'] and passed['row_budget_pass'])
        bad = reference.copy(); bad[0, 0, 0] += .1
        rejected, _, _ = metrics(reference, bad, [1024], [0], policy)
        self.assertFalse(rejected['element_budget_pass']); self.assertFalse(rejected['row_budget_pass'])


if __name__ == '__main__':
    unittest.main()
