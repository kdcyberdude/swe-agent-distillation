import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import test_inference_adk_31b_prefill512_screen as fixtures

HERE=Path(__file__).resolve().parents[1]/'inference_records/performance/31b_mfu50_20261018/preparation';sys.path.insert(0,str(HERE))
loader=importlib.util.spec_from_file_location('prefill512_audit',HERE/'audit_prefill512.py');audit=importlib.util.module_from_spec(loader);loader.loader.exec_module(audit)


class Audit(unittest.TestCase):
    def fixture(self,root,fault=None):
        fixtures.Screen().run_case(root,fault)
        paths=[root/(key+'.jsonl') for key in ('inputs','outputs','grades')];label=root/'public.jsonl'
        return dict(reference_requests=str(paths[0]),long_context_sources_sha256={str(p):audit.sha(p) for p in paths},
            datasets=[dict(name='retrieval',path=str(label),sha256=audit.sha(label))],overrides=dict(model='fixture'),pp_layer_partition=[10]*6,serving_gpu_uuids=[])

    def evaluate(self,root,spec):
        with (patch.object(audit,'hardware',lambda *a:dict(all_six_DRAM_PCIe_coverage_passed=True)),
            patch.object(audit,'boards',lambda *a:dict(min_power_coverage=1)),patch.object(audit,'server_phase_rates',lambda *a:dict(measured_requests=6))):
            return audit.evaluate(root,spec)

    def test_independent_full_work_quality_and_positive_real_budget_witness(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/'valid';spec=self.fixture(root);report=self.evaluate(root,spec)
            self.assertTrue(report['short_quality_screen_passed']);self.assertTrue(report['actual_native512_batches_verified']);self.assertEqual(report['public_correct'],21)
            for row in report['measurements'].values():self.assertEqual(row['useful_FLOPs'],6*audit.work(11))

    def test_independent_partial_public_and_phase_boundary_frozen_failures(self):
        with tempfile.TemporaryDirectory() as d:
            for fault in ('public','logprob'):
                root=Path(d)/fault;spec=self.fixture(root,fault);report=self.evaluate(root,spec)
                self.assertFalse(report['short_quality_screen_passed']);self.assertFalse(report['full_candidate_quality_qualified'])
                self.assertEqual(report['original_natural_responses'],1 if fault=='public' else 14)

    def test_reject_correct_but_changed_tokens_and_capacity_only_execution(self):
        with tempfile.TemporaryDirectory() as d:
            for fault in ('token','budget'):
                root=Path(d)/fault;spec=self.fixture(root)
                if fault=='token':
                    path=root/'prefill512_screen/responses.jsonl';rows=[json.loads(l) for l in path.read_text().splitlines()];rows[8]['reply']['choices'][0]['token_ids'][-1]=2
                else:
                    path=root/'request_pipeline_steps.jsonl';rows=[json.loads(l) for l in path.read_text().splitlines()]
                    for r in rows:
                        if r['phase']=='native512':r['total_tokens']=2048
                path.write_text(''.join(json.dumps(r)+'\n' for r in rows))
                with self.assertRaises(ValueError):self.evaluate(root,spec)


if __name__=='__main__':unittest.main()
