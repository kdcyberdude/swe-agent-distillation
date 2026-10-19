import importlib.util
from pathlib import Path
import sys
import unittest

HERE=Path(__file__).resolve().parents[1]/'inference_records/performance/31b_mfu50_20261018/preparation';sys.path.insert(0,str(HERE))
loader=importlib.util.spec_from_file_location('placement_audit',HERE/'audit_partition_quality_diagnostic.py');audit=importlib.util.module_from_spec(loader);loader.loader.exec_module(audit)


class Audit(unittest.TestCase):
    def fixture(self,wrong=False):
        prompt=[9]*149;requests=[];responses=[]
        for call,budget in enumerate((2048,1024,2048,1024),1):
            payload=dict(model='fixture',prompt=prompt,add_special_tokens=False,temperature=0.,seed=42,max_tokens=512,return_token_ids=True)
            requests.append(dict(call=call,phase='case831_'+str(call),dataset='gsm8k',index=831,token_budget=budget,payload=payload))
            responses.append(dict(call=call,reply=dict(choices=[dict(index=0,token_ids=[1],text='####0' if wrong else '####42',finish_reason='stop')],usage=dict(prompt_tokens=149,completion_tokens=1,prompt_tokens_details=dict(cached_tokens=0)))))
        return requests,responses,prompt,'####42',dict(token_ids=[1],text='####42'),'fixture'

    def test_independent_correct_and_wrong_stable_repeats(self):
        for wrong in (False,True):
            report=audit.regrade(*self.fixture(wrong));self.assertEqual(report['all_four_public_correct'],not wrong);self.assertTrue(report['all_four_token_text_finish_identical'])

    def test_reject_wrong_budget_order_or_hidden_policy_change(self):
        for field,value in [('token_budget',1024),('index',830)]:
            values=self.fixture();values[0][0][field]=value
            with self.assertRaises(ValueError):audit.regrade(*values)

    def test_changed_repeated_output_is_not_called_stable(self):
        values=self.fixture();values[1][-1]['reply']['choices'][0]['token_ids']=[2]
        self.assertFalse(audit.regrade(*values)['all_four_token_text_finish_identical'])


if __name__=='__main__':unittest.main()
