import importlib.util
from pathlib import Path
import unittest

PATH=Path(__file__).resolve().parents[1]/'inference_records/performance/31b_mfu50_20261018/preparation'
import sys
sys.path.insert(0,str(PATH))
spec=importlib.util.spec_from_file_location('canary_recovery',PATH/'recover_budget_canary.py');audit=importlib.util.module_from_spec(spec);spec.loader.exec_module(audit)


class Recovery(unittest.TestCase):
    def fixture(self):
        requests=[];responses=[];logged=[];inputs={};stock={};scores={};answers=[dict(answer='####42') for _ in range(832)]
        for call,index in enumerate((85,408,340,828,829,830,831),1):
            key='gsm8k',index;inputs[key]=[index]*149;stock[key]=dict(token_ids=[1],text='####42');scores[key]=True
            payload=dict(model='fixture',prompt=inputs[key],add_special_tokens=False,temperature=0.,seed=42,max_tokens=512,return_token_ids=True)
            requests.append(dict(call=call,repeat=0,dataset='gsm8k',index=index,payload=payload))
            choice=dict(index=0,token_ids=[1],text='####42' if call<7 else '####0',finish_reason='stop')
            responses.append(dict(call=call,reply=dict(choices=[choice],usage=dict(prompt_tokens=149,completion_tokens=1,prompt_tokens_details=dict(cached_tokens=0)))))
            logged.append(dict(call=call,repeat=0,dataset='gsm8k',index=index,native_B1_passed=True,candidate_passed=call<7,native_B1_tokens_and_text_identical=call<7))
        return requests,responses,logged,inputs,answers,stock,scores

    def test_regrade_closed_failure_without_synthesizing_summary(self):
        rows=audit.regrade(*self.fixture());self.assertEqual(len(rows),7);self.assertFalse(rows[-1]['candidate_passed'])

    def test_reject_cached_changed_prompt_or_false_grade(self):
        for fault in ('cache','prompt','grade'):
            with self.subTest(fault=fault):
                values=self.fixture()
                if fault=='cache':values[1][0]['reply']['usage']['prompt_tokens_details']['cached_tokens']=1
                elif fault=='prompt':values[0][0]['payload']['prompt']=[9]
                else:values[2][-1]['candidate_passed']=True
                with self.assertRaises(ValueError):audit.regrade(*values)


if __name__=='__main__':unittest.main()
