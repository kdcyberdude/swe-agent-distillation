"""Focused CPU-only realized head/source and unchanged terminal binding gates."""
import copy
import unittest

import e2b_actor_density_v6 as worker
from e2b_completion_runtime_witness_v1 import CompletionWitness
from e2b_cycle_runtime_witness_v1 import CycleWitness
from e2b_sampler_distribution_witness_v4 import DensityWitness


def head_fixture():
    value={'realized_head_dtype':'torch.float32','realized_soft_cap':30.,'realized_scale':1.,
        'realized_logits_as_input':False,'top_hf_head_dtype':'float32','text_hf_head_dtype':'float32',
        'language_hf_head_dtype':'float32','head_weight_dtype':'torch.bfloat16','head_weight_shape':[262144,1536],
        'classic_runner':True,'enforce_eager':True,'async_scheduling':False,'max_model_len':32768,
        'worker_pid':123,'CUDA_VISIBLE_DEVICES':worker.UUIDS[0],
        'processor_source':'/installed/processor.py','processor_source_sha256':'a'*64,'observer_source_sha256':'b'*64}
    packet={'source_sha256':{'/installed/processor.py':'a'*64,str(worker.HERE/'e2b_cycle_runtime_witness_v1.py'):'b'*64}}
    return value,packet


class Tests(unittest.TestCase):
    def test_realized_head_is_fresh_worker_and_source_bound(self):
        value,packet=head_fixture();self.assertIs(worker.validate_head_witness(value,packet,123),value)
        for field,new in [('realized_head_dtype','torch.bfloat16'),('text_hf_head_dtype',None),
            ('language_hf_head_dtype',None),('worker_pid',124),('CUDA_VISIBLE_DEVICES',worker.UUIDS[2]),
            ('processor_source_sha256','c'*64),('observer_source_sha256','c'*64)]:
            bad=copy.deepcopy(value);bad[field]=new
            with self.assertRaises(ValueError):worker.validate_head_witness(bad,packet,123)

    def test_completion_observer_keeps_original_sampler_and_root_RPC(self):
        self.assertIs(CompletionWitness.e2b_begin_distribution_witness,DensityWitness.e2b_begin_distribution_witness)
        self.assertIs(CompletionWitness.e2b_cycle_runtime_witness_v1,CycleWitness.e2b_cycle_runtime_witness_v1)

    def test_actual_v2_distribution_terminal_contract_and_rejections(self):
        body={'request_id':'fixture','prompt':[2,3],'seed':7}
        parsed={'generated_token_ids':[4,5],'raw_generated_logprobs':[-.2,-.3],'finish_reason':'length','stop_reason':None}
        witness={'all_passed':True,'worker_pid':123,'engine_request_id':'cmpl-fixture-0',
            'internal_engine_request_id':'cmpl-fixture-0-1234abcd','CUDA_VISIBLE_DEVICES':worker.UUIDS[0],
            'steps':[{'sampled_token_id':token,'raw_model_logprob':score,'sampling_logprob':score,
                'density_basis':'e2b_observed_neutral_distribution_v2','engine_request_id':'cmpl-fixture-0-1234abcd',
                'external_engine_request_id':'cmpl-fixture-0','actual_sampling_seed':7,
                'prompt_ids_sha256':worker.ids_sha([2,3]),'action_index':index}
                for index,(token,score) in enumerate(zip([4,5],[-.2,-.3]))]}
        self.assertEqual(worker.terminal_witness(body,parsed,witness,{'worker_pid':123})['generated_token_ids'],[4,5])
        for field,new in [('density_basis','legacy'),('engine_request_id','cmpl-other-0-1234abcd'),
            ('external_engine_request_id','cmpl-other-0'),('raw_model_logprob',-.21),('sampled_token_id',6)]:
            bad=copy.deepcopy(witness);bad['steps'][0][field]=new
            with self.assertRaises(ValueError):worker.terminal_witness(body,parsed,bad,{'worker_pid':123})


if __name__=='__main__':unittest.main()
