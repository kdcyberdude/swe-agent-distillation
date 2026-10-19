import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import test_inference_adk_31b_budget_canary as fixtures

PATH=Path(__file__).resolve().parents[1]/'inference_records/performance/31b_mfu50_20261018/preparation/audit_budget_canary.py'
sys.path.insert(0,str(PATH.parent));loader=importlib.util.spec_from_file_location('canary_audit_CPU',PATH);audit=importlib.util.module_from_spec(loader);loader.loader.exec_module(audit)


class CanaryAudit(unittest.TestCase):
    def fixture(self,root,fault=None):
        fixtures.Canary().run_case(root,fault)
        return dict(reference_requests=str(root/'inputs.jsonl'),b1_reference=dict(outputs=str(root/'outputs.jsonl'),grades=str(root/'grades.jsonl'),
            sha256={str(root/name):audit.sha(root/name) for name in ('outputs.jsonl','grades.jsonl')}),
            overrides=dict(model='fixture'),docker_image='fixture',pp_layer_partition=[12,12,8,9,7,12])

    def evaluate(self,root,spec):
        data=dict(gsm8k=[dict(answer='####42') for _ in range(1319)],humaneval=[dict(entry_point='f',test='host-only') for _ in range(164)])
        with patch.object(audit,'datasets',lambda _:data),patch.object(audit,'sandbox',lambda *a:True),patch.object(audit,'code_answer',lambda text,item:text):return audit.evaluate(root,spec)

    def test_independent_regrading_of30_real_controller_files(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/'valid';spec=self.fixture(root);value=self.evaluate(root,spec)
            self.assertTrue(value['short_canary_passed']);self.assertEqual(value['original_natural_responses'],30)
            self.assertFalse(value['full_quality_qualified']);self.assertFalse(value['sustained_50pct_qualified'])

    def test_preserves_first_loss_or_unstable_repeat_as_failed_canary(self):
        with tempfile.TemporaryDirectory() as d:
            for fault in ('loss','repeat'):
                root=Path(d)/fault;spec=self.fixture(root,fault);value=self.evaluate(root,spec)
                self.assertFalse(value['short_canary_passed']);self.assertEqual(value['original_natural_responses'],1 if fault=='loss' else 16)

    def test_rejects_incorrect_public_answer_and_capacity_only_witness(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/'invalid';spec=self.fixture(root);path=root/'budget_canary/responses.jsonl';original=path.read_text();rows=[json.loads(l) for l in original.splitlines()]
            rows[0]['reply']['choices'][0]['text']='####0';path.write_text(''.join(json.dumps(r)+'\n' for r in rows))
            with self.assertRaises(ValueError):self.evaluate(root,spec)
            path.write_text(original);path=root/'request_pipeline_steps.jsonl';rows=[json.loads(l) for l in path.read_text().splitlines()]
            for row in rows:row['token_budget']=2048
            path.write_text(''.join(json.dumps(r)+'\n' for r in rows))
            with self.assertRaises(ValueError):self.evaluate(root,spec)


if __name__=='__main__':unittest.main()
