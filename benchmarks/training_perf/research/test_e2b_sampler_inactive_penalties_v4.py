"""Installed penalty bypass and unchanged inactive buffer evidence; CPU only."""
import copy
from unittest.mock import patch
import unittest
import torch
from test_e2b_sampler_distribution_witness_v1 import fixture
from e2b_sampler_distribution_witness_v4 import observe_step,tensor_sha


def inputs():
    values=fixture();metadata=values['metadata']
    metadata.presence_penalties=torch.tensor([float('nan')])
    metadata.frequency_penalties=torch.tensor([91.5])
    metadata.repetition_penalties=torch.tensor([-77.])
    digest=tensor_sha(values['raw_logits'])
    values['penalty_branch']={'called':True,'no_penalties':True,'returned_same_tensor':True,'before_sha256':digest,'after_sha256':digest}
    return values


class PenaltyBranch(unittest.TestCase):
    def test_actual_installed_no_penalty_branch_ignores_raw_garbage(self):
        from vllm.v1.sample.sampler import Sampler
        from vllm.v1.sample import sampler
        values=inputs();before=[t.clone() for t in (values['metadata'].presence_penalties,
            values['metadata'].frequency_penalties,values['metadata'].repetition_penalties)]
        with patch.object(sampler,'apply_all_penalties',side_effect=AssertionError('inactive buffers must not be read')):
            output=Sampler.apply_penalties(values['raw_logits'],values['metadata'],[])
        self.assertIs(output,values['raw_logits']);result=observe_step(**values)
        self.assertTrue(result['passed']);self.assertFalse(result['legacy_capture_available'])
        self.assertIn('nonfinite sampler scalar',result['legacy_capture_error'])
        self.assertEqual(result['raw_penalty_metadata']['frequency_penalties']['value_text'],'91.5')
        self.assertEqual(result['raw_penalty_metadata']['repetition_penalties']['value_text'],'-77.0')
        for original,current in zip(before,(values['metadata'].presence_penalties,
                values['metadata'].frequency_penalties,values['metadata'].repetition_penalties)):
            self.assertTrue(torch.equal(original.view(torch.uint8),current.view(torch.uint8)))
        self.assertFalse(torch.cuda.is_initialized())
    def test_active_penalty_or_non_neutral_request_rejected_even_same_token(self):
        for field in ['active','requested','changed_branch','changed_vocabulary']:
            values=inputs()
            if field=='active':values['metadata'].no_penalties=False;values['penalty_branch']['no_penalties']=False
            if field=='requested':values['params'].presence_penalty=.5
            if field=='changed_branch':values['penalty_branch']['after_sha256']='0'*64
            if field=='changed_vocabulary':values['topk_input'][0,0]+=.125
            self.assertFalse(observe_step(**values)['passed'])


if __name__=='__main__':torch.set_num_threads(2);unittest.main(verbosity=2)
