from pathlib import Path
from types import SimpleNamespace as N
import sys
import unittest
from unittest.mock import patch

import torch

LAB=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(LAB/'adapters'))
import vllm30_actual_head_row_observer_v1 as observer


class Processor:
    def _get_logits(self,hidden):return self.raw


class Model:
    def compute_logits(self,hidden):
        self.calls+=1
        return 30*torch.tanh(self.logits_processor._get_logits(hidden)/30)


def fixture():
    processor=Processor()
    processor.raw=torch.linspace(-4,4,262144,dtype=torch.bfloat16).reshape(1,-1)
    model=Model();model.logits_processor=processor;model.calls=0
    hidden=torch.arange(5376,dtype=torch.float32).to(torch.bfloat16).reshape(1,-1)
    controls=N(temperature=N(np=[1.]),top_p=N(np=[1.]),top_k=N(np=[262144]),min_p=N(np=[0.]),vocab_size=262144)
    sampler=N(sampling_states=controls,logprobs_mode='raw_logprobs',trace_replay_state=None,
              needs_logits_processing=[False],penalties_state=N(use_penalty=[False]))
    runner=N(is_last_pp_rank=True,_grpo_v2_requests={'native':{'prompt_sha256':observer.ids_sha([2]),'prompt_token_count':1}},
             req_states=N(total_len=N(gpu=torch.tensor([3])),all_token_ids=N(gpu=torch.tensor([[2,4,6]]))),
             batch_sharder=None,speculator=None,model=model,sampler=sampler)
    batch=N(req_ids=['native'],idx_mapping_np=[0],logits_indices=torch.tensor([0]),num_draft_tokens=0)
    target={'label':'target','prefix_tokens':3,'request_prompt_sha256':observer.ids_sha([2]),
            'request_prompt_tokens':1,'prefix_ids_sha256':observer.ids_sha([2,4,6]),'target_token_id':7,'reference':{}}
    config={'targets':[target],'vocab_size':262144}
    delegated=[]
    def original(runner,hidden,batch,grammar):
        delegated.append((runner,hidden,batch,grammar))
        logits=runner.model.compute_logits(hidden[batch.logits_indices])
        score=torch.log_softmax(logits.float(),dim=-1)[0,9]
        sampled=N(sampled_token_ids=torch.tensor([[9]]),logprobs_tensors=N(logprob_token_ids=torch.tensor([[9]]),logprobs=score.reshape(1,1)))
        return sampled,torch.tensor([1]),torch.tensor([0])
    return runner,hidden,batch,config,original,delegated


class ObserverChecks(unittest.TestCase):
    def test_actual_delegate_once_and_restores_original_attributes(self):
        runner,hidden,batch,config,original,delegated=fixture();captured=[]
        with patch.object(observer,'armed',return_value={'root_authorized_once':True}), \
             patch.object(observer,'rank_identity',return_value={'pp_rank':2,'uuid':'test'}), \
             patch.object(observer,'write_capture',side_effect=lambda c,label,h,r,t:captured.append((h,r))):
            wrapped=observer.wrap_sample(original,config,'pin',torch)
            result=wrapped(runner,hidden,batch,None)
            self.assertEqual(len(delegated),1);self.assertEqual(runner.model.calls,1)
            self.assertEqual(int(result[0].sampled_token_ids[0,0]),9)
            self.assertNotIn('compute_logits',runner.model.__dict__)
            self.assertNotIn('_get_logits',runner.model.logits_processor.__dict__)
            self.assertEqual(len(captured),1)
            row,receipt=captured[0];self.assertTrue(torch.equal(row,hidden))
            self.assertNotEqual(row.data_ptr(),hidden.data_ptr())
            expected=runner.model.compute_logits(hidden).float()[0]
            self.assertEqual(receipt['target_raw_logprob'],float(torch.log_softmax(expected,dim=-1)[7]))
            self.assertEqual(receipt['FP32_logsumexp'],float(torch.logsumexp(expected,dim=-1)))
            self.assertEqual(receipt['query_position'],2)
            self.assertFalse(receipt['optimizer_admission'])
            wrapped(runner,hidden,batch,None)
            self.assertEqual(len(captured),1);self.assertEqual(len(delegated),2)
        self.assertFalse(torch.cuda.is_initialized())

    def test_unarmed_pass_through_preserves_return_identity(self):
        runner,hidden,batch,config,_,_=fixture();sentinel=object();calls=[]
        def original(*args):calls.append(args);return sentinel
        with patch.object(observer,'armed',return_value=None):
            self.assertIs(observer.wrap_sample(original,config,'pin',torch)(runner,hidden,batch,None),sentinel)
        self.assertEqual(len(calls),1);self.assertEqual(runner.model.calls,0)

    def test_prefix_or_controls_fault_rejected_before_compute(self):
        for fault in ('prefix','controls'):
            runner,hidden,batch,config,original,delegated=fixture()
            if fault=='prefix':config['targets'][0]['prefix_ids_sha256']='0'*64
            else:runner.sampler.sampling_states.temperature.np=[.5]
            with patch.object(observer,'armed',return_value={}):
                with self.assertRaises(RuntimeError):observer.wrap_sample(original,config,'pin',torch)(runner,hidden,batch,None)
            self.assertEqual(delegated,[]);self.assertEqual(runner.model.calls,0)

    def test_exception_restores_both_methods(self):
        runner,hidden,batch,config,_,_=fixture()
        def failed(*args):raise RuntimeError('sample failed')
        with patch.object(observer,'armed',return_value={}):
            with self.assertRaisesRegex(RuntimeError,'sample failed'):
                observer.wrap_sample(failed,config,'pin',torch)(runner,hidden,batch,None)
        self.assertNotIn('compute_logits',runner.model.__dict__)
        self.assertNotIn('_get_logits',runner.model.logits_processor.__dict__)


if __name__=='__main__':unittest.main()
