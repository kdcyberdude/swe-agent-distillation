import importlib.util
from pathlib import Path
import sys
import unittest

HERE=Path(__file__).resolve().parents[1]/'inference_records/performance/31b_mfu50_20261018/preparation';sys.path.insert(0,str(HERE))
loader=importlib.util.spec_from_file_location('prefix_audit',HERE/'audit_prefix_replay.py');audit=importlib.util.module_from_spec(loader);loader.loader.exec_module(audit)


class Audit(unittest.TestCase):
    def fixture(self,wrong=False):
        requests=[];responses=[];inputs={i:[i]*117 for i in audit.INDICES};stock={i:dict(token_ids=[1],text='####42') for i in audit.INDICES};answers=[dict(answer='####42')]*832
        for call,(repeat,budget,index) in enumerate(((r,b,i) for r,b in enumerate((1024,2048,1024)) for i in audit.INDICES),1):
            payload=dict(model='fixture',prompt=inputs[index],add_special_tokens=False,temperature=0.,seed=42,max_tokens=512,return_token_ids=True)
            requests.append(dict(call=call,repeat=repeat,phase='prefix_'+str(repeat),dataset='gsm8k',index=index,token_budget=budget,payload=payload))
            responses.append(dict(call=call,reply=dict(choices=[dict(index=0,token_ids=[1],text='####0' if wrong and index==831 else '####42',finish_reason='stop')],usage=dict(prompt_tokens=117,completion_tokens=1,prompt_tokens_details=dict(cached_tokens=0)))))
        return requests,responses,inputs,answers,stock,'fixture'

    def test_independent_correct_and_stable_wrong_prefixes(self):
        for wrong in (False,True):
            result=audit.regrade(*self.fixture(wrong));self.assertEqual(result['all21_public_correct'],not wrong);self.assertTrue(result['all_prefixes_token_text_finish_identical'])

    def test_reject_changed_prefix_order_and_cache(self):
        for fault in ('order','cache'):
            values=self.fixture()
            if fault=='order':values[0][0]['index']=831
            else:values[1][0]['reply']['usage']['prompt_tokens_details']['cached_tokens']=1
            with self.assertRaises(ValueError):audit.regrade(*values)

    def test_correct_changed_repeat_remains_unstable(self):
        values=self.fixture();values[1][-1]['reply']['choices'][0]['token_ids']=[2]
        result=audit.regrade(*values);self.assertTrue(result['all21_public_correct']);self.assertFalse(result['all_prefixes_token_text_finish_identical'])


if __name__=='__main__':unittest.main()
