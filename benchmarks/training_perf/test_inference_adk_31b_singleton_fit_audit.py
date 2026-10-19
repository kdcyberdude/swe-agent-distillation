import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import test_inference_adk_31b_singleton_fit as controller_tests

HERE=Path(__file__).resolve().parents[2]/'benchmarks/inference_records/performance/31b_mfu50_20261018/preparation'
sys.path.insert(0,str(HERE))
import audit_singleton_fit as audit


class IndependentRegrade(unittest.TestCase):
    def fixture(self,root,fault=None):
        controller_tests.Singleton().run_prefix(str(root),fault)
        spec=dict(reference_requests=str(root/'inputs.jsonl'),b1_reference=dict(outputs=str(root/'outputs.jsonl'),grades=str(root/'reference_grades.jsonl')),model_name='fixture')
        return spec

    def grade(self,spec,root):
        with patch.object(audit,'datasets',return_value=dict(gsm8k=[dict(answer='####42')]*832,retrieval=[dict(answer='####42')]*18)):
            return audit.regrade(spec,root/'quality')

    def test_complete_success_and_early_failure_are_independently_reproduced(self):
        for fault in (None,'loss','repeat'):
            with self.subTest(fault=fault),tempfile.TemporaryDirectory() as name:
                root=Path(name);spec=self.fixture(root,fault);result=self.grade(spec,root)
                self.assertEqual(result['long_context_passed'],fault is None)
                self.assertEqual(result['responses'],15 if fault is None else 3 if fault=='loss' else 8)

    def test_changed_natural_cap_or_corrupt_controller_grade_is_rejected(self):
        for fault in ('cap','grade'):
            with self.subTest(fault=fault),tempfile.TemporaryDirectory() as name:
                root=Path(name);spec=self.fixture(root)
                path=root/('quality/requests.jsonl' if fault=='cap' else 'quality/grades.json')
                if fault=='cap':
                    rows=[json.loads(line) for line in path.read_text().splitlines()];rows[0]['payload']['max_tokens']=1024;path.write_text(''.join(json.dumps(r)+'\n' for r in rows))
                else:
                    rows=json.loads(path.read_text());rows[0]['public_grader_passed']=False;path.write_text(json.dumps(rows))
                with self.assertRaises(AssertionError):self.grade(spec,root)


if __name__=='__main__':unittest.main()
