"""CPU prospective witness/HTTP binding gates; no server or model loads."""
import copy
import unittest
import e2b_actor_density_v2 as worker


def fixture():
    body={'request_id':'fixture','prompt':[2,3],'seed':7}
    parsed={'generated_token_ids':[4,5],'raw_generated_logprobs':[-.2,-.3],'finish_reason':'length','stop_reason':None}
    witness={'all_passed':True,'worker_pid':123,'engine_request_id':'cmpl-fixture-0','CUDA_VISIBLE_DEVICES':worker.UUIDS[0],
        'steps':[{'sampled_token_id':t,'raw_model_logprob':lp,'sampling_logprob':lp,
            'density_basis':'e2b_observed_neutral_distribution_v1','engine_request_id':'cmpl-fixture-0',
            'actual_sampling_seed':7,'prompt_ids_sha256':worker.ids_sha([2,3]),'action_index':i}
            for i,(t,lp) in enumerate(zip([4,5],[-.2,-.3]))]}
    return body,parsed,witness,{'worker_pid':123}


class Transport(unittest.TestCase):
    def test_complete_natural_terminal_binding(self):
        self.assertEqual(worker.terminal_witness(*fixture())['generated_token_ids'],[4,5])
    def test_seed_prompt_raw_score_uuid_and_terminal_token_reject(self):
        mutations=[lambda w:w.update(CUDA_VISIBLE_DEVICES=worker.UUIDS[2]),
            lambda w:w['steps'][0].update(actual_sampling_seed=8),
            lambda w:w['steps'][0].update(prompt_ids_sha256='0'*64),
            lambda w:w['steps'][0].update(raw_model_logprob=-.21),
            lambda w:w['steps'][-1].update(sampled_token_id=6)]
        for mutate in mutations:
            args=fixture();mutate(args[2])
            with self.assertRaises(ValueError):worker.terminal_witness(*args)


if __name__=='__main__':unittest.main(verbosity=2)
