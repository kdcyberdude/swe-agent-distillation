"""CPU near-one derivative/correspondence checks, not serving qualification."""
import unittest
import torch
from e2b_stable_selected_logprob_v1 import selected


class Stable(unittest.TestCase):
    def test_forward_exact_and_confident_target_residual_preserved(self):
        logits=torch.tensor([[25.,0.,-5.],[1.,-.25,2.]],dtype=torch.float32,requires_grad=True)
        targets=torch.tensor([0,2]);incoming=torch.tensor([-.03125,.5])
        scores=selected(logits,targets);standard=torch.log_softmax(logits,-1).gather(1,targets[:,None]).squeeze(1)
        self.assertTrue(torch.equal(scores,standard));scores.backward(incoming)
        p=torch.softmax(logits.detach().double(),-1);p.scatter_(1,targets[:,None],0)
        expected=-incoming.double()[:,None]*p;expected.scatter_(1,targets[:,None],(incoming.double()*p.sum(-1))[:,None])
        self.assertTrue(torch.allclose(logits.grad.double(),expected,atol=1e-14,rtol=2e-7))
        normal=torch.autograd.grad(standard,logits,grad_outputs=incoming)[0]
        self.assertEqual(float(normal[0,0]),0.);self.assertNotEqual(float(logits.grad[0,0]),0.)
    def test_saturated_all_rows_have_zero_sum_jacobian(self):
        logits=torch.tensor([[27.,-.5,-2.,-10.]],requires_grad=True);selected(logits,torch.tensor([0])).sum().backward()
        self.assertLess(abs(float(logits.grad.sum())),1e-18)


if __name__=='__main__':torch.set_num_threads(2);unittest.main(verbosity=2)
