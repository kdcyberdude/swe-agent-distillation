"""Retain terminal failures; never read an unfinished native run as complete."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import audit


class Tests(unittest.TestCase):
    def fixture(self, root):
        art = root / 'artifacts'; bundle = art / 'e2b_native_boundary_candidate_v37'; bundle.mkdir(parents=True)
        out = art / 'e2b_native_boundary_v37'; (out / 'generation/cache').mkdir(parents=True)
        (out / 'generation/native_controls.jsonl').write_text('{"partial":true}\n')
        (out / 'generation/cache/disposable').write_text('privatecache')
        (bundle / 'spec.json').write_text(json.dumps(dict(label='adk-e2b-native-boundary-20261017-v37', output=str(out), bundle=str(bundle))))
        job = root / 'benchmarks/results/training_perf/gpu_queue/jobs/adk-e2b-native-boundary-20261017-v37'; job.mkdir(parents=True)
        (root / 'benchmarks/inference_records/performance/adk_inference_20m_20261016').mkdir(parents=True)
        return art, job

    def test_failed_terminal_attempt_retains_partial_bytes_and_never_imports_torch(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); art, job = self.fixture(root)
            (job / 'receipt.json').write_text(json.dumps(dict(label='adk-e2b-native-boundary-20261017-v37', exit_code=1, reason='completed')))
            with patch.object(audit, 'ROOT', root), patch.object(audit, 'ART', art), patch.dict(os.environ, CUDA_VISIBLE_DEVICES=''):
                audit.main()
            retained = root / 'benchmarks/inference_records/performance/adk_inference_20m_20261016/e2b_native_boundary_v37'
            self.assertEqual((retained / 'generation/native_controls.jsonl').read_bytes(), b'{"partial":true}\n')
            self.assertFalse((retained / 'generation/cache').exists())
            result = json.loads((retained / 'closed_audit.json').read_text())
            self.assertFalse(result['passed']); self.assertEqual(result['GPU_successors_admitted'], 0)
            self.assertNotIn('torch', sys.modules)

    def test_missing_terminal_receipt_cannot_be_audited_or_retained_as_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); art, job = self.fixture(root)
            with patch.object(audit, 'ROOT', root), patch.object(audit, 'ART', art), patch.dict(os.environ, CUDA_VISIBLE_DEVICES=''):
                with self.assertRaises(FileNotFoundError): audit.main()
            self.assertFalse((root / 'benchmarks/inference_records/performance/adk_inference_20m_20261016/e2b_native_boundary_v37').exists())

    def test_previous_terminal_attempt_cannot_close_the_pending_v37_attempt(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); art, job = self.fixture(root)
            old = art / 'e2b_native_boundary_candidate_v31'; old.mkdir()
            old_label = 'adk-e2b-native-boundary-20261017-v31'
            (old / 'spec.json').write_text(json.dumps(dict(label=old_label, output=str(art / 'old_output'))))
            old_job = job.parent / old_label; old_job.mkdir()
            (old_job / 'receipt.json').write_text(json.dumps(dict(label=old_label, exit_code=1, reason='completed')))
            with patch.object(audit, 'ROOT', root), patch.object(audit, 'ART', art), patch.dict(os.environ, CUDA_VISIBLE_DEVICES=''):
                with self.assertRaises(FileNotFoundError): audit.main()
            self.assertFalse((root / 'benchmarks/inference_records/performance/adk_inference_20m_20261016/e2b_native_boundary_v37').exists())

    def test_foreign_receipt_cannot_be_copied_into_the_v37_job(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); art, job = self.fixture(root)
            (job / 'receipt.json').write_text(json.dumps(dict(label='adk-e2b-native-boundary-20261017-v31', exit_code=0, reason='completed')))
            with patch.object(audit, 'ROOT', root), patch.object(audit, 'ART', art), patch.dict(os.environ, CUDA_VISIBLE_DEVICES=''):
                with self.assertRaisesRegex(ValueError, 'different native attempt'): audit.main()
            self.assertFalse((root / 'benchmarks/inference_records/performance/adk_inference_20m_20261016/e2b_native_boundary_v37').exists())


if __name__ == '__main__': unittest.main()
