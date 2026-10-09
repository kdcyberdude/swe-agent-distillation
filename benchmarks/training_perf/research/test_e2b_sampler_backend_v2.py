"""CPU classic-backend arming/restoration; no real sampler/GPU witness."""
from types import SimpleNamespace
import unittest
from e2b_sampler_distribution_witness_v2 import DensityWitness


class Backend(unittest.TestCase):
    def test_v2_backend_rejected_before_accessing_classic_sampler(self):
        worker=SimpleNamespace(vllm_config=SimpleNamespace(use_v2_model_runner=True))
        with self.assertRaisesRegex(ValueError,'classic model runner'):
            DensityWitness.e2b_begin_distribution_witness(worker,'cmpl-fixture-0','a'*64,'','',2)
    def test_classic_arm_then_empty_take_restores_methods_without_claim(self):
        forward=lambda *a,**kw:None;topk_forward=lambda *a,**kw:None
        sampler=SimpleNamespace(forward=forward,topk_topp_sampler=SimpleNamespace(forward=topk_forward))
        worker=SimpleNamespace(vllm_config=SimpleNamespace(use_v2_model_runner=False,speculative_config=None),
            model_runner=SimpleNamespace(sampler=sampler,use_async_scheduling=False))
        armed=DensityWitness.e2b_begin_distribution_witness(worker,'cmpl-fixture-0','a'*64,'','',2)
        self.assertTrue(armed['armed']);self.assertIsNot(sampler.forward,forward)
        result=DensityWitness.e2b_take_distribution_witness(worker,'cmpl-fixture-0')
        self.assertFalse(result['all_passed']);self.assertEqual(result['steps'],[])
        self.assertIs(sampler.forward,forward);self.assertIs(sampler.topk_topp_sampler.forward,topk_forward)


if __name__=='__main__':unittest.main(verbosity=2)
