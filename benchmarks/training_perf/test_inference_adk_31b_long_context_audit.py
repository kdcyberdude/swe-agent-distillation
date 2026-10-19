import copy
from pathlib import Path
import runpy
import unittest

AUDIT=runpy.run_path(str(Path(__file__).resolve().parents[1]/'inference_records/performance/31b_mfu50_20261018/preparation/audit_long_context.py'))


def response():
    return dict(reply=dict(choices=[dict(token_ids=[1],text='x',finish_reason='stop',logprobs=dict(top_logprobs=[{str(i):-float(i) for i in range(5)}]))]))


class IndependentAudit(unittest.TestCase):
    def test_exact_and_tolerated_logprob_matches(self):
        a=response();b=copy.deepcopy(a);self.assertTrue(AUDIT['frozen'](a,b))
        b['reply']['choices'][0]['logprobs']['top_logprobs'][0]['0']=.0004
        self.assertTrue(AUDIT['frozen'](a,b))

    def test_changed_topset_tokens_finish_nonfinite_or_excess_logprob_rejected(self):
        for fault in ('keys','tokens','finish','nonfinite','logprob'):
            a=response();b=copy.deepcopy(a);choice=b['reply']['choices'][0];lp=choice['logprobs']['top_logprobs'][0]
            if fault=='keys':lp['other']=lp.pop('0')
            elif fault=='tokens':choice['token_ids']=[2]
            elif fault=='finish':choice['finish_reason']='length'
            elif fault=='nonfinite':lp['0']=float('nan')
            else:lp['0']=.0006
            with self.subTest(fault=fault):self.assertFalse(AUDIT['frozen'](a,b))

    def test_http_peak_is_observed_from_intervals(self):
        self.assertEqual(AUDIT['peak']([dict(before_ns=i,after_ns=10+i) for i in range(6)]),6)
        self.assertEqual(AUDIT['peak']([dict(before_ns=i*2,after_ns=i*2+1) for i in range(6)]),1)
        with self.assertRaises(ValueError):AUDIT['peak']([dict(before_ns=2,after_ns=1)])


if __name__=='__main__':unittest.main()
