"""CPU neutral/no-op proof + negative mutation/config tests; no actor/GPU."""
from types import SimpleNamespace
import unittest
import torch
from e2b_sampler_distribution_witness_v1 import observe_step


def fixture():
    params=SimpleNamespace(temperature=1.,top_p=1.,top_k=0,min_p=0.,presence_penalty=0.,frequency_penalty=0.,repetition_penalty=1.,min_tokens=0,logit_bias=None)
    metadata=SimpleNamespace(temperature=torch.ones(1),top_p=None,top_k=None,presence_penalties=torch.zeros(1),frequency_penalties=torch.zeros(1),
        repetition_penalties=torch.ones(1),all_greedy=False,no_penalties=True,thinking_budget_state_holder=None,
        logitsprocs=SimpleNamespace(argmax_invariant=[object()],non_argmax_invariant=[object()]),allowed_token_ids_mask=None,bad_words_token_ids={},spec_token_ids=[[]])
    logits=torch.tensor([[.5,-.25,1.25]],dtype=torch.float32)
    return dict(params=params,metadata=metadata,raw_logits=logits,topk_input=logits.clone(),k=None,p=None,sampled_id=1,
        raw_logprob=float(torch.log_softmax(logits,-1)[0,1]),logprobs_mode='raw_logprobs')


class Witness(unittest.TestCase):
    def test_observed_noop_preserves_loaded_processors_and_legacy_unavailable(self):
        result=observe_step(**fixture());self.assertTrue(result['passed']);self.assertTrue(result['loaded_processors_observed'])
        self.assertEqual(result['legacy_capture_step']['density_basis'],'unavailable');self.assertIsNone(result['legacy_capture_step']['sampling_logprob'])
        self.assertEqual(result['density_basis'],'e2b_observed_neutral_distribution_v1')
    def test_mutated_nonsampled_vocabulary_coordinate_rejected(self):
        inputs=fixture();inputs['topk_input'][0,0]+=.125;result=observe_step(**inputs)
        self.assertFalse(result['passed']);self.assertIsNone(result['sampling_logprob']);self.assertFalse(result['full_vocab_logits_byte_equal'])
    def test_config_non_neutral_even_with_same_selected_token_rejected(self):
        for field,value in [('temperature',.5),('top_k',8),('min_p',.1)]:
            inputs=fixture();setattr(inputs['params'],field,value)
            if field=='temperature':inputs['metadata'].temperature[0]=value
            if field=='top_k':inputs['metadata'].top_k=torch.tensor([value]);inputs['k']=inputs['metadata'].top_k
            self.assertFalse(observe_step(**inputs)['passed'])
    def test_signed_zero_byte_change_and_selected_score_mismatch_rejected(self):
        inputs=fixture();inputs['raw_logits'][0,0]=0.;inputs['topk_input'][0,0]=-0.
        inputs['raw_logprob']=float(torch.log_softmax(inputs['raw_logits'],-1)[0,1]);self.assertFalse(observe_step(**inputs)['passed'])
        inputs=fixture();inputs['raw_logprob']-=.01
        with self.assertRaises(ValueError):observe_step(**inputs)


if __name__=='__main__':torch.set_num_threads(2);unittest.main(verbosity=2)
