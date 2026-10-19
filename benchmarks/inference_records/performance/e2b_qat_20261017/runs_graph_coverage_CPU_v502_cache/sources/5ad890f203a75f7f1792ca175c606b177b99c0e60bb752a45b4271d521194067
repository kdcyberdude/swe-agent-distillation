from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
from inference_adk_graph_coverage_readout import category, native_compatible


class GraphCoverageTests(unittest.TestCase):
    def setUp(self):
        path=Path(__file__).resolve().parents[1]/'inference_records/performance/e2b_qat_20261017/preparation/native_sampling_v460/native_cudagraph_utils.py'
        self.compatible=native_compatible(path)

    def desc(self,tokens):
        return NS(num_tokens=tokens,num_reqs=128,uniform_token_count=None,
                  max_query_len=5,num_active_loras=0,num_ubatches=1)

    def test_exact_512_boundary_and_overflow_use_actual_native_predicate(self):
        self.assertTrue(self.compatible(self.desc(512),100,512,None,0,5,1))
        for count in (513,520,560,600,640):
            self.assertFalse(self.compatible(self.desc(512),128,count,None,0,5,1))

    def test_640_potential_coverage_keeps_other_native_guards(self):
        self.assertTrue(self.compatible(self.desc(640),128,640,None,0,5,1))
        for args in [(129,640,None,0,5,1),(128,640,None,0,6,1),
                     (128,640,None,1,5,1),(128,640,None,0,5,2)]:
            with self.subTest(args=args):self.assertFalse(self.compatible(self.desc(640),*args))

    def test_committed_prefill_is_separate_from_no_prefill_above_limit(self):
        row=dict(queries=400,non_useful_scheduled_queries=240,uncached_prefill_tokens=0)
        self.assertEqual(category(row,16384,512),'no_committed_prefill_above_limit')
        row['uncached_prefill_tokens']=1
        self.assertEqual(category(row,16384,512),'with_committed_prefill')

    def test_unused_slots_count_for_graph_size_and_never_become_useful_work(self):
        row=dict(queries=512,non_useful_scheduled_queries=1,uncached_prefill_tokens=0,useful_matrix_flops=7)
        self.assertEqual(category(row,16384,512),'no_committed_prefill_above_limit')
        self.assertEqual(row['useful_matrix_flops'],7)
        row['non_useful_scheduled_queries']=0
        self.assertEqual(category(row,16384,512),'no_committed_prefill_within_limit')


if __name__=='__main__':unittest.main()
