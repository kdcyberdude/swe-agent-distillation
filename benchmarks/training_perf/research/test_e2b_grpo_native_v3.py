"""CPU mask/position and local precision/VJP restoration checks; no base load."""
from types import SimpleNamespace
from unittest.mock import patch
import unittest
import torch
from torch import nn
import e2b_grpo_native_v3 as native


def flags():return [getattr(owner,key) for owner,key in native.PRECISION_FLAGS]


class TinyPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding=nn.Embedding(8,4,dtype=torch.bfloat16)
        self.lm_head=nn.Linear(4,8,bias=False,dtype=torch.bfloat16)
        self.lm_head.requires_grad_(False)
        self.config=SimpleNamespace(final_logit_softcapping=30.)
        self.body_observed=[]
    def forward(self,ids):
        self.body_observed.append(flags())
        states=self.embedding(ids)
        states.register_hook(lambda gradient:(self.body_observed.append(flags()) or gradient))
        return states


class NativeTests(unittest.TestCase):
    def test_head_scope_restores_forward_backward_and_exception(self):
        original=flags()
        try:
            for owner,key in native.PRECISION_FLAGS:setattr(owner,key,True)
            observed=[];states=torch.randn(2,4,dtype=torch.bfloat16,requires_grad=True)
            weight=torch.randn(8,4,dtype=torch.bfloat16)
            original_mm=torch.mm
            def cpu_mm(x,w,**kwargs):
                observed.append(flags());self.assertEqual(kwargs,{'out_dtype':torch.float32})
                return original_mm(x.float(),w.float())
            with patch('torch.mm',side_effect=cpu_mm):scores=native.ScopedFrozenHead.apply(states,weight)
            self.assertEqual(flags(),[True]*4)
            original_backward=native.FrozenHead.backward
            def backward(ctx,incoming):observed.append(flags());return original_backward(ctx,incoming)
            incoming=torch.randn_like(scores)
            with patch.object(native.FrozenHead,'backward',side_effect=backward):scores.backward(incoming)
            self.assertEqual(flags(),[True]*4);self.assertEqual(observed,[[False]*4]*2)
            self.assertTrue(torch.equal(states.grad,(incoming@weight.float()).to(torch.bfloat16)))
            with self.assertRaises(ValueError),native.strict_head_math():raise ValueError('fixture failure')
            self.assertEqual(flags(),[True]*4)
        finally:
            for (owner,key),value in zip(native.PRECISION_FLAGS,original):setattr(owner,key,value)
    def test_true_masks_preceding_positions_and_body_flags(self):
        torch.manual_seed(7);policy=TinyPolicy()
        segment=native.objective.Segment.from_dict({'input_ids':[2,3,4,5,6],
            'action_mask':[False,False,True,False,True],'old_logprobs':[None,None,-1.,None,-1.],
            'resum_segment_index':1})
        original=flags();original_mm=torch.mm
        with patch('torch.mm',side_effect=lambda x,w,**kwargs:original_mm(x.float(),w.float())):
            scores=native.score_selected_actions(policy,segment,chunk_size=1)
            expected=policy.embedding(torch.tensor([3,5])).float()@policy.lm_head.weight.float().t()
            expected=torch.log_softmax(torch.tanh(expected/30)*30,-1)[torch.arange(2),torch.tensor([4,6])]
            self.assertTrue(torch.equal(scores,expected));scores.sum().backward()
        self.assertEqual(flags(),original);self.assertTrue(all(f==original for f in policy.body_observed))
        touched=torch.count_nonzero(policy.embedding.weight.grad,dim=1).nonzero().flatten().tolist()
        self.assertEqual(touched,[3,5]);self.assertIsNone(policy.lm_head.weight.grad)
    def test_loss_reuses_clipped_objective_and_original_group_denominators(self):
        segment=native.objective.Segment.from_dict({'input_ids':[2,3], 'action_mask':[False,True],
            'old_logprobs':[None,-.5],'resum_segment_index':0})
        score=torch.tensor([-.4],requires_grad=True)
        with patch.object(native,'score_selected_actions',return_value=score):
            loss=native.segment_loss(None,segment,.8,compaction_action_count=5,compaction_count=2)
        expected=native.objective.clipped_grpo_loss(score,torch.tensor([-.5]),.8,clip_epsilon=.2)/10
        self.assertTrue(torch.equal(loss,expected))
        with self.assertRaises(ValueError):native.segment_loss(None,segment,1.,compaction_action_count=0,compaction_count=2)


if __name__=='__main__':torch.set_num_threads(2);unittest.main(verbosity=2)
