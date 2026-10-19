import math
import unittest

import inference_31b_norm_determinism as norm


class Norm(unittest.TestCase):
    def test_declared_FP32_bound_is_finite_small_and_width_dependent(self):
        values=[norm.reduction_relative_bound(n) for n in norm.WIDTHS]
        self.assertTrue(all(math.isfinite(v) and 0<v<.0002 for v in values));self.assertEqual(values,sorted(values))

    def test_native_AST_requires_exactly_one_declared_function(self):
        with self.assertRaises(ValueError):norm.native_function('def other(): pass')
        with self.assertRaises(ValueError):norm.native_function('def rms_norm(): pass\ndef rms_norm(): pass')

    def test_interval_accepts_native_and_rejects_a_corrupted_result(self):
        import torch
        x=torch.tensor([[1.,2.,-3.,.5]],dtype=torch.bfloat16);weight=torch.tensor([.75,-2.,1.5,0.],dtype=torch.bfloat16)
        for w in (None,weight):
            ideal,low,high=norm.reference_and_interval(x,w,1e-6)
            z=x.float()*torch.rsqrt(x.float().square().mean(-1,keepdim=True)+1e-6)
            actual=(z if w is None else z.to(torch.bfloat16)*w).to(torch.bfloat16)
            self.assertTrue(norm.numerical_report(actual,ideal,low,high)['passed'])
            corrupt=actual.clone();corrupt[0,0]+=torch.tensor(.25,dtype=torch.bfloat16)
            self.assertFalse(norm.numerical_report(corrupt,ideal,low,high)['passed'])


if __name__=='__main__':unittest.main()
