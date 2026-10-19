from types import SimpleNamespace as NS
import unittest

from inference_adk_prefill_completion import PrefillCompletion, prefill_flops, window_bounds


def step(start, count, *, new=False, prompt=6):
    return NS(preempted_req_ids=None, scheduled_spec_decode_tokens={}, scheduled_encoder_inputs={},
              num_scheduled_tokens={'r': count}, total_num_scheduled_tokens=count,
              scheduled_new_reqs=[NS(req_id='r', prompt_token_ids=list(range(prompt)), num_computed_tokens=start)] if new else [],
              scheduled_cached_reqs=NS(req_ids=[] if new else ['r'], num_computed_tokens=[] if new else [start], resumed_req_ids=set()))


LEDGER = dict(model_type='gemma4_text', projections_per_query=10,
              attention=[dict(flops_per_pair=2, window=None), dict(flops_per_pair=4, window=2)])


class Completion(unittest.TestCase):
    def test_inflight_prefill_steps_credit_original_positions_once(self):
        state = PrefillCompletion(); a=step(0,4,new=True); b=step(4,4); c=step(8,1)
        for i, output in enumerate((a,b,c)):
            state.scheduled(output, i+1, 'measured')
        self.assertEqual(len(state.pending),3)
        rows=[state.completed(output,10+i) for i,output in enumerate((a,b,c))]
        self.assertEqual([(q['begin'],q['end']) for row in rows for q in row['queries']],[(0,4),(4,6),(6,6)])
        self.assertEqual(sum(prefill_flops(LEDGER,r['queries']) for r in rows),60+2*21+4*11)
        self.assertFalse(state.pending)
        with self.assertRaises(KeyError):state.completed(a,20)

    def test_recompute_gap_prefix_cache_and_preemption_rejected(self):
        for start in (0,3,5):
            state=PrefillCompletion(); state.scheduled(step(0,4,new=True),0,'warmup')
            with self.assertRaises(ValueError):state.scheduled(step(start,1),1,'measured')
        for output in (step(1,1,new=True),step(0,1025,new=True)):
            with self.assertRaises(ValueError):PrefillCompletion().scheduled(output,0,'measured')
        output=step(0,4,new=True);output.preempted_req_ids={'r'}
        with self.assertRaises(ValueError):PrefillCompletion().scheduled(output,0,'measured')

    def test_window_bounds_do_not_prorate_boundary_steps_or_count_decode(self):
        def row(i,start,end,begin,stop):
            return dict(sequence=i,before_ns=start,ready_ns=end,queries=[dict(begin=begin,end=stop)])
        rows=[row(1,0,11,0,2),row(2,12,18,2,4),row(3,19,22,4,6),row(4,13,17,6,6)]
        result=window_bounds(rows,LEDGER,10,20)
        self.assertEqual(result['prefill_FLOPs_lower'],prefill_flops(LEDGER,[dict(begin=2,end=4)]))
        self.assertEqual(result['prefill_FLOPs_upper'],60+42+44)
        self.assertEqual(result['boundary_model_steps'],2)
        self.assertEqual(result['contained_model_steps'],2)
        with self.assertRaises(ValueError):window_bounds(rows+[rows[0]],LEDGER,10,20)


if __name__=='__main__':unittest.main()
