"""CPU VJP/frozen-weight contract; mock only CUDA-only mm output overload."""
import unittest
from unittest.mock import patch
import torch
from e2b_fp32_head_autograd_v1 import project


class VJP(unittest.TestCase):
    def test_fp32_incoming_retained_and_output_cast_only_after_matmul(self):
        states=torch.tensor([[.25,-1.],[2.,-.5]],dtype=torch.bfloat16,requires_grad=True)
        weight=torch.tensor([[1.,2.],[1.,2.],[.5,-1.]],dtype=torch.bfloat16)
        incoming=torch.tensor([[1.00390625,-1.,0.],[.10013,.02019,-.94112]],dtype=torch.float32)
        def cuda_overload(x,y,*,out_dtype):
            self.assertEqual(out_dtype,torch.float32);self.assertEqual(x.dtype,torch.bfloat16);self.assertEqual(y.dtype,torch.bfloat16)
            return x.float().matmul(y.float())
        with patch('torch.mm',side_effect=cuda_overload):output=project(states,weight)
        output.backward(incoming)
        expected=incoming.matmul(weight.float()).to(torch.bfloat16)
        prematurely_rounded=incoming.to(torch.bfloat16).matmul(weight)
        self.assertTrue(torch.equal(states.grad,expected));self.assertFalse(torch.equal(expected,prematurely_rounded))
        self.assertIsNone(weight.grad);self.assertEqual(output.dtype,torch.float32)
    def test_trainable_head_rejected(self):
        with self.assertRaises(ValueError):project(torch.ones(1,2,dtype=torch.bfloat16),torch.ones(3,2,dtype=torch.bfloat16,requires_grad=True))


if __name__=='__main__':torch.set_num_threads(2);unittest.main(verbosity=2)
