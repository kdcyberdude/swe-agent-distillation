import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType
import unittest
from unittest.mock import patch

from test_inference_adk_prefill_completion import step


class SchedulerForwarding(unittest.TestCase):
    def test_native_arguments_result_and_completion_identity_are_preserved(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name);mode=root/'request_pipeline_mode.json';mode.write_text(json.dumps(dict(phase='measured')))
            output=step(0,4,new=True);model_result=object();native_result=object();calls=[]
            class Native:
                def __init__(self,*args,**kwargs):calls.append(('init',args,kwargs))
                def schedule(self,throttle_prefills=False):
                    calls.append(('schedule',throttle_prefills));return output
                def update_from_output(self,*args):
                    calls.append(('update',args));return native_result
            parent=ModuleType('inference_31b_prefill_budget');parent.BudgetScheduler=Native;parent.MODE=mode
            path=Path(__file__).with_name('inference_31b_completion_scheduler.py')
            loader=importlib.util.spec_from_file_location('completion_CPU',path);module=importlib.util.module_from_spec(loader)
            with patch.dict(sys.modules,{'inference_31b_prefill_budget':parent}):loader.loader.exec_module(module)
            with patch.object(module.time,'monotonic_ns',side_effect=[100,200]):
                scheduler=module.CompletionBudgetScheduler(1,config=2)
                self.assertIs(scheduler.schedule(True),output)
                self.assertIs(scheduler.update_from_output(output,model_result),native_result)
            self.assertEqual(calls,[('init',(1,),dict(config=2)),('schedule',True),('update',(output,model_result))])
            row=json.loads((root/'completed_model_steps.jsonl').read_text())
            self.assertEqual((row['before_ns'],row['ready_ns'],row['phase']),(100,200,'measured'))
            self.assertEqual(row['queries'],[dict(request_id='r',prompt_tokens=6,begin=0,end=4)])
            self.assertFalse(scheduler.prefill_completion.pending)


if __name__=='__main__':unittest.main()
