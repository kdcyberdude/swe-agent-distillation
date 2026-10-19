import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType,SimpleNamespace
import unittest
from unittest.mock import patch


class Scheduler(unittest.TestCase):
    def test_native512_then2K_and_restoration_on_failure(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);mode=root/'mode.json';steps=root/'steps.jsonl'
            class Native:
                def schedule(self,throttle_prefills=False):
                    if self.fail:raise RuntimeError('native fixture failure')
                    n=self.max_num_scheduled_tokens;return SimpleNamespace(total_num_scheduled_tokens=n,num_scheduled_tokens={'r':n})
            parent=ModuleType('inference_31b_request_pipeline');parent.MODE=mode;parent.STEPS=steps;parent.RequestPipelineScheduler=Native
            native=ModuleType('vllm.v1.core.sched.async_scheduler');native.AsyncScheduler=Native
            loader=importlib.util.spec_from_file_location('prefill512_CPU',Path(__file__).with_name('inference_31b_prefill512.py'));module=importlib.util.module_from_spec(loader)
            with patch.dict(sys.modules,{'inference_31b_request_pipeline':parent,'vllm.v1.core.sched.async_scheduler':native}):loader.loader.exec_module(module)
            obj=module.Prefill512Scheduler();obj.max_num_scheduled_tokens=2048;obj.fail=False;obj.running=[];obj.waiting=[];obj.vllm_config=SimpleNamespace(max_concurrent_batches=7)
            for budget in (512,2048):
                mode.write_text(json.dumps(dict(phase='fixture',isolated=False,token_budget=budget)));self.assertEqual(obj.schedule().total_num_scheduled_tokens,budget);self.assertEqual(obj.max_num_scheduled_tokens,2048)
            recorded=steps.read_bytes();obj.fail=True;mode.write_text(json.dumps(dict(phase='fixture',isolated=False,token_budget=512)))
            with self.assertRaises(RuntimeError):obj.schedule()
            self.assertEqual(obj.max_num_scheduled_tokens,2048);self.assertEqual(steps.read_bytes(),recorded)
            obj.fail=False
            for wrong in (True,1024,4096):
                mode.write_text(json.dumps(dict(phase='fixture',isolated=False,token_budget=wrong)))
                with self.assertRaises(ValueError):obj.schedule()
            self.assertEqual(steps.read_bytes(),recorded)


if __name__=='__main__':unittest.main()
