"""CPU-only tests for predeclared head numerical readout, no model/GPU."""
import unittest
import torch
from e2b_head_numerical_v1 import metric


class Metrics(unittest.TestCase):
    def test_forward_absolute_gate_rejects_sparse_bad_coordinate(self):
        reference=torch.tensor([-.5,-1.,-2.,0.],dtype=torch.float64)
        result=metric(reference,reference);self.assertTrue(result['passed'])
        candidate=reference.clone();candidate[1]+=.006
        result=metric(candidate,reference);self.assertFalse(result['passed']);self.assertEqual(result['largest_coordinate'],[1])
    def test_gradient_row_gate_and_global_gate_are_independent(self):
        reference=torch.ones(2,2,dtype=torch.float64);self.assertTrue(metric(reference,reference,gradient=True)['passed'])
        candidate=reference.clone();candidate[0]*=1.02
        result=metric(candidate,reference,gradient=True);self.assertGreater(result['relative_L2'],.01);self.assertFalse(result['passed'])
        reference=torch.tensor([[1.,1.],[1e-3,1e-3]],dtype=torch.float64);candidate=reference.clone();candidate[1,0]+=.0001
        result=metric(candidate,reference,gradient=True);self.assertLess(result['relative_L2'],.01);self.assertEqual(result['violating_rows'],[1]);self.assertFalse(result['passed'])


if __name__=='__main__':torch.set_num_threads(2);unittest.main(verbosity=2)
