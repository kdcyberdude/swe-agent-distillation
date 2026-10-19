import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType,SimpleNamespace
import unittest
from unittest.mock import patch


class BudgetScheduler(unittest.TestCase):
    def fixture(self,root):
        mode=root/'mode.json';steps=root/'steps.jsonl'
        class Native:
            def schedule(self,throttle_prefills=False):
                if self.fail:raise RuntimeError('native fixture failure')
                count=self.max_num_scheduled_tokens
                return SimpleNamespace(total_num_scheduled_tokens=count,num_scheduled_tokens={'r':count})
        class Parent(Native):pass
        parent=ModuleType('inference_31b_request_pipeline');parent.MODE=mode;parent.STEPS=steps;parent.RequestPipelineScheduler=Parent
        native=ModuleType('vllm.v1.core.sched.async_scheduler');native.AsyncScheduler=Native
        path=Path(__file__).with_name('inference_31b_prefill_budget.py');loader=importlib.util.spec_from_file_location('budget_CPU',path);module=importlib.util.module_from_spec(loader)
        with patch.dict(sys.modules,{'inference_31b_request_pipeline':parent,'vllm.v1.core.sched.async_scheduler':native}):loader.loader.exec_module(module)
        obj=module.BudgetScheduler();obj.max_num_scheduled_tokens=2048;obj.fail=False;obj.running=[];obj.waiting=[];obj.vllm_config=SimpleNamespace(max_concurrent_batches=7)
        return obj,mode,steps

    def test_native_budget_and_engine_capacity_restore(self):
        with tempfile.TemporaryDirectory() as d:
            obj,mode,steps=self.fixture(Path(d))
            for budget in (2048,1024,2048):
                mode.write_text(json.dumps(dict(phase='fixture',isolated=False,token_budget=budget)));out=obj.schedule()
                self.assertEqual(out.total_num_scheduled_tokens,budget);self.assertEqual(obj.max_num_scheduled_tokens,2048)
            rows=[json.loads(l) for l in steps.read_text().splitlines()]
            self.assertEqual([r['token_budget'] for r in rows],[2048,1024,2048]);self.assertTrue(all(r['pipeline_batches']==7 and not r['isolated'] for r in rows))

    def test_native_exception_restores_capacity_without_success_witness(self):
        with tempfile.TemporaryDirectory() as d:
            obj,mode,steps=self.fixture(Path(d));obj.fail=True;mode.write_text(json.dumps(dict(phase='fixture',isolated=False,token_budget=1024)))
            with self.assertRaises(RuntimeError):obj.schedule()
            self.assertEqual(obj.max_num_scheduled_tokens,2048);self.assertFalse(steps.exists())

    def test_unsupported_modes_fail_before_native_execution(self):
        with tempfile.TemporaryDirectory() as d:
            obj,mode,steps=self.fixture(Path(d))
            for value in (dict(isolated=True,token_budget=1024),dict(isolated=False,token_budget=512),dict(isolated=False,token_budget=True)):
                mode.write_text(json.dumps(dict(phase='fixture',**value)))
                with self.subTest(mode=value),self.assertRaises(ValueError):obj.schedule()
            self.assertEqual(obj.max_num_scheduled_tokens,2048);self.assertFalse(steps.exists())


if __name__=='__main__':unittest.main()
