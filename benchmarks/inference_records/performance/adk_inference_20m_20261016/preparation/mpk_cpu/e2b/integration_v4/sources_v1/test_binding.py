import importlib.util
import json
from pathlib import Path
import sys
import unittest

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[4]
spec=importlib.util.spec_from_file_location('cache_binding',HERE/'cache_binding.py')
b=importlib.util.module_from_spec(spec);sys.modules[spec.name]=b;spec.loader.exec_module(b)

class NativeBinding(unittest.TestCase):
    def test_shuffled_page_gather_preserves_logical_positions(self):
        plan=b.gather_plan([2,0,3],(4,1,4,512),10,0)
        self.assertEqual(plan.slots,(8,9,10,11,0,1,2,3,12,13))
        self.assertEqual((plan.start,plan.stop,plan.head_dim),(0,10,256))
    def test_sliding_does_not_read_reclaimed_prefix(self):
        table=[-1]*8+[3,1]
        plan=b.gather_plan(table,(5,1,256,512),2560,512)
        self.assertEqual((plan.start,plan.stop),(2048,2560))
        self.assertEqual(plan.slots[:2],(768,769))
        self.assertEqual(plan.slots[-2:],(510,511))
    def test_reject_required_missing_pages_and_wrong_schema(self):
        for table,shape,n,w in [([1],(2,1,4,512),8,0),([-1],(2,1,4,512),2,0),
                                ([3],(2,1,4,512),2,0),([0],(2,2,4,512),2,0)]:
            with self.assertRaises(ValueError):b.gather_plan(table,shape,n,w)
    def test_actual_three_eos_ids(self):
        generation=json.loads((ROOT/'models/gemma-4-E2B-it/generation_config.json').read_text())
        policy=b.stop_policy(generation,512,26000)
        self.assertEqual(policy['eos_ids'],frozenset([1,106,50]))
        with self.assertRaises(ValueError):b.stop_policy({'eos_token_id':[1,106]},512,26000)
    def test_first_native_stop_no_candidate_call(self):
        policy=b.stop_policy({'eos_token_id':[1,106,50]},512,26000)
        def forbidden(*a):raise AssertionError('must stop before another model step')
        self.assertEqual(b.generate_greedy(50,forbidden,policy)['token_ids'],[50])
    def test_position_and_total_cap_contract_fixture(self):
        calls=[]
        def step(token,position):
            calls.append((token,position))
            return 7 if len(calls)==1 else 106
        policy=b.stop_policy({'eos_token_id':[1,106,50]},3,26000)
        result=b.generate_greedy(6,step,policy)
        self.assertEqual(calls,[(6,26000),(7,26001)])
        self.assertEqual(result['token_ids'],[6,7,106])
        self.assertEqual(result['finish_reason'],'stop')
        # Fixture verifies loop mechanics only; not model-generated tokens.
    def test_remaining_context_limit(self):
        with self.assertRaises(ValueError):b.stop_policy({'eos_token_id':[1,106,50]},512,32700)
        policy=b.stop_policy({'eos_token_id':[1,106,50]},1,32767)
        self.assertEqual(b.generate_greedy(8,lambda *a:None,policy)['finish_reason'],'length')

if __name__=='__main__':unittest.main()
