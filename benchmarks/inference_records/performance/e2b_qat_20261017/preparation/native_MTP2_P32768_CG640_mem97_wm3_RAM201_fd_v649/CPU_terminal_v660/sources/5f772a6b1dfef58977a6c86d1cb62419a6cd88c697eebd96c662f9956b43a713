"""Reject disabled caches, reset/ambiguous counters and boundary-crossing scrapes."""
from copy import deepcopy
import unittest

from inference_adk_prefix_cache_readout import summarize


def fixture():
    samples=[]
    for i in range(3):
        metrics={}
        for rank in range(6):
            metrics[f'vllm:cache_config_info{{engine="{rank}",enable_prefix_caching="True"}}']=1
            metrics[f'vllm:prefix_cache_queries_total{{engine="{rank}"}}']=1000+100*i
            metrics[f'vllm:prefix_cache_hits_total{{engine="{rank}"}}']=400+40*i
        samples.append(dict(before=dict(monotonic_ns=(i+2)*10**9),
            after=dict(monotonic_ns=(i+2.1)*10**9),metrics=metrics))
    return samples


class PrefixCache(unittest.TestCase):
    def test_token_weighted_six_rank_deltas_and_boundaries(self):
        samples=fixture()
        outside=deepcopy(samples[-1]);outside['before']['monotonic_ns']=4.9e9;outside['after']['monotonic_ns']=5.1e9
        result=summarize(samples+[outside],1,5)
        self.assertTrue(result['APC_enabled_all_six'])
        self.assertEqual(result['interior_scrapes'],3)
        self.assertEqual(result['queried_tokens'],1200)
        self.assertEqual(result['cached_tokens'],480)
        self.assertEqual(result['token_hit_rate'],.4)

    def test_disabled_or_missing_rank_rejected(self):
        for kind in ('disabled','missing'):
            samples=fixture();metrics=samples[1]['metrics']
            key='vllm:cache_config_info{engine="4",enable_prefix_caching="True"}'
            value=metrics.pop(key)
            if kind=='disabled':metrics[key.replace('True','False')]=value
            with self.assertRaisesRegex(ValueError,'APC enabled'):summarize(samples,1,5)

    def test_reset_invalid_duplicate_or_inconsistent_counter_rejected(self):
        for kind in ('reset','negative','nan','duplicate','too_many_hits'):
            samples=fixture();key='vllm:prefix_cache_hits_total{engine="2"}'
            if kind=='reset':samples[1]['metrics'][key]=0
            elif kind=='negative':samples[1]['metrics'][key]=-1
            elif kind=='nan':samples[1]['metrics'][key]=float('nan')
            elif kind=='duplicate':samples[1]['metrics'][key.replace('}',',model="other"}')]=440
            else:samples[2]['metrics'][key]=1000
            with self.subTest(kind=kind),self.assertRaises(ValueError):summarize(samples,1,5)

    def test_zero_queries_reports_unknown_ratio(self):
        samples=fixture()
        for sample in samples:
            for key in sample['metrics']:
                if 'prefix_cache_' in key:sample['metrics'][key]=0
        self.assertIsNone(summarize(samples,1,5)['token_hit_rate'])

    def test_bad_clock_order_and_insufficient_coverage_rejected(self):
        samples=fixture()
        samples[1]['after']['monotonic_ns']=samples[1]['before']['monotonic_ns']-1
        with self.assertRaisesRegex(ValueError,'clocks'):summarize(samples,1,5)
        with self.assertRaisesRegex(ValueError,'unordered'):summarize(list(reversed(fixture())),1,5)
        with self.assertRaisesRegex(ValueError,'two wholly'):summarize(fixture(),3.5,5)
        with self.assertRaisesRegex(ValueError,'interval'):summarize(fixture(),5,1)


if __name__=='__main__':
    unittest.main()
