"""Reject foreign/stale receipts and preserve actual partial paired attempts."""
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
        art=root/'art';bundle=art/'e2b_native_load_hook_candidate_v42';bundle.mkdir(parents=True)
        out=art/'e2b_native_load_hook_v42';(out/'forward/generation/cache').mkdir(parents=True)
        (out/'forward/generation/native_controls.jsonl').write_text('{"partial":true}\n')
        (out/'forward/generation/cache/private').write_text('cache')
        spec=bundle/'spec.json';spec.write_text(json.dumps(dict(label=audit.LABEL,bundle=str(bundle),output=str(out/'forward'),phase='forward')))
        job=root/'benchmarks/results/training_perf/gpu_queue/jobs'/audit.LABEL;job.mkdir(parents=True)
        (job/'job.json').write_text(json.dumps(dict(label=audit.LABEL,command=['python','entry','--spec',str(spec),'--spec-sha256',audit.sha(spec)])))
        (root/'benchmarks/inference_records/performance/adk_inference_20m_20261016').mkdir(parents=True)
        retained=root/'benchmarks/inference_records/performance/adk_inference_20m_20261016/e2b_native_load_hook_v42'
        return art,job,retained

    def test_failed_phase_is_retained_without_cache_or_torch_import(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);art,job,retained=self.fixture(root)
            (job/'receipt.json').write_text(json.dumps(dict(label=audit.LABEL,exit_code=1,reason='completed')))
            with patch.object(audit,'ROOT',root),patch.object(audit,'ART',art),patch.dict(os.environ,CUDA_VISIBLE_DEVICES=''):
                audit.main()
            self.assertEqual((retained/'forward/generation/native_controls.jsonl').read_bytes(),b'{"partial":true}\n')
            self.assertFalse((retained/'forward/generation/cache').exists())
            result=json.loads((retained/'closed_audit.json').read_text());self.assertFalse(result['passed']);self.assertEqual(result['GPU_successors_admitted'],0)
            self.assertNotIn('torch',sys.modules)

    def test_unfinished_or_previous_attempt_cannot_close_pending_pair(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);art,job,retained=self.fixture(root)
            old=job.parent/'adk-e2b-native-boundary-20261017-v37';old.mkdir()
            (old/'receipt.json').write_text(json.dumps(dict(label=old.name,exit_code=1,reason='completed')))
            with patch.object(audit,'ROOT',root),patch.object(audit,'ART',art),patch.dict(os.environ,CUDA_VISIBLE_DEVICES=''):
                with self.assertRaises(FileNotFoundError):audit.main()
            self.assertFalse(retained.exists())

    def test_foreign_terminal_receipt_cannot_close_v42(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);art,job,retained=self.fixture(root)
            (job/'receipt.json').write_text(json.dumps(dict(label='adk-e2b-native-boundary-20261017-v37',exit_code=0,reason='completed')))
            with patch.object(audit,'ROOT',root),patch.object(audit,'ART',art),patch.dict(os.environ,CUDA_VISIBLE_DEVICES=''):
                with self.assertRaisesRegex(ValueError,'different native attempt'):audit.main()
            self.assertFalse(retained.exists())

    def test_terminal_job_must_bind_the_actual_frozen_pair_spec(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);art,job,retained=self.fixture(root)
            (job/'receipt.json').write_text(json.dumps(dict(label=audit.LABEL,exit_code=0,reason='completed')))
            data=json.loads((job/'job.json').read_text());data['command'][-1]='foreign-sha';(job/'job.json').write_text(json.dumps(data))
            with patch.object(audit,'ROOT',root),patch.object(audit,'ART',art),patch.dict(os.environ,CUDA_VISIBLE_DEVICES=''):
                with self.assertRaisesRegex(ValueError,'exact V42 spec'):audit.main()
            self.assertFalse(retained.exists())


if __name__ == '__main__':unittest.main()
