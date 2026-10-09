"""Focused stdlib checks: paired weighting, uncertainty and honest censoring."""
import copy
from pathlib import Path
import unittest
from unittest.mock import patch

import analyze_sft_quality_pair_v1 as analysis


class AnalysisTests(unittest.TestCase):
    def test_paired_repo_sampling_uses_token_weighting_and_seed(self):
        native = {"a": {"nll_sum": 6., "target_tokens": 3},
                  "b": {"nll_sum": 10., "target_tokens": 1}}
        candidate = {"a": {"nll_sum": 6.03, "target_tokens": 3},
                     "b": {"nll_sum": 10.01, "target_tokens": 1}}
        result = analysis.bootstrap(native,candidate,samples=1000,seed=7)
        self.assertAlmostEqual(result["upper95_nats_per_token"], .01)
        self.assertEqual(result,analysis.bootstrap(native,candidate,samples=1000,seed=7))
        bad=copy.deepcopy(candidate);bad["a"]["target_tokens"]=4
        with self.assertRaises(ValueError):analysis.bootstrap(native,bad,samples=10)
        with self.assertRaises(ValueError):analysis.bootstrap(native,candidate,samples=10001)

    def test_heterogeneous_repo_uncertainty_not_just_global_point(self):
        native={str(i):{"nll_sum":10.,"target_tokens":10} for i in range(23)}
        candidate=copy.deepcopy(native)
        candidate['0']['nll_sum']+=2.
        result=analysis.bootstrap(native,candidate,samples=1000)
        point=2/230
        self.assertLess(point,.01)
        self.assertGreater(result['upper95_nats_per_token'],.01)

    def test_small_baseline_gain_or_already_met_target_censored(self):
        loop={"seconds":12.,"joules":24.}
        result=analysis.observed_target(2.,1.995,1.994,.01,loop,loop)
        self.assertEqual(result['status'],'CENSORED_BASELINE_GAIN_NOT_BEYOND_MARGIN')
        result=analysis.observed_target(2.,1.9,1.89,.01,loop,loop,candidate_initial=1.905)
        self.assertEqual(result['status'],'CENSORED_CANDIDATE_INITIAL_ALREADY_MEETS_TARGET')

    def test_only_observed6_crossing_interval_no_fake_interpolation(self):
        native={"seconds":20.,"joules":60.};candidate={"seconds":10.,"joules":30.}
        result=analysis.observed_target(2.,1.9,1.905,.01,native,candidate)
        self.assertEqual(result['candidate']['observed_checkpoint'],6)
        self.assertEqual(result['candidate']['crossing_seconds_interval'],[0.,10.])
        result=analysis.observed_target(2.,1.9,1.93,.01,native,candidate)
        self.assertEqual(result['candidate']['status'],'RIGHT_CENSORED_TARGET_NOT_REACHED_AT6')

    def test_success_requires_terminal_receipt_and_both_quality_checkpoints(self):
        item={'receipt':{'exit_code':0,'reason':'completed'},'result':{},'quality':{'initial':{},'update6':{}}}
        self.assertTrue(analysis.completed(item))
        bad=copy.deepcopy(item);bad['receipt']['reason']='gpu_memory_limit'
        self.assertFalse(analysis.completed(bad))
        bad=copy.deepcopy(item);del bad['quality']['update6']
        self.assertFalse(analysis.completed(bad))

    def test_full_schema_readout_and_same_role_rejection_on_retained_fixture(self):
        # A mocked identity comparison using retained candidate JSON schema.
        # This fabricates no result file and establishes no actual quality claim.
        path=Path(__file__).resolve().parents[3]/'benchmarks/results/training_perf/gpu_queue/jobs/e2b_sft_quality_pointer_v1_r6'
        candidate=analysis.load_job(path)
        native=copy.deepcopy(candidate)
        native['result']['softmax']='torch';native['result']['checkpoint_cache']='none'
        command=native['job']['command']
        command[command.index('--softmax')+1]='torch'
        command[command.index('--checkpoint-cache')+1]='none'
        with patch.object(analysis,'load_job',side_effect=[native,candidate]):
            result=analysis.analyze(path,path,samples=10)
        self.assertEqual(result['status'],'PILOT_NLL_NONINFERIORITY_SUPPORTED')
        self.assertEqual(result['final_delta_nats_per_token'],0.)
        self.assertFalse(result['automatic_promotion'])
        self.assertIsNone(result['stages'][0]['complete_pipeline_joules'])
        with patch.object(analysis,'load_job',side_effect=[candidate,candidate]):
            with self.assertRaisesRegex(ValueError,'roles'):
                analysis.analyze(path,path,samples=10)


if __name__=='__main__':unittest.main(verbosity=2)
