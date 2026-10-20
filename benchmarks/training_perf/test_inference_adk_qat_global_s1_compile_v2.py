"""Reuse device-free admission tests and prove the stage-only host declaration."""
import inspect
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import inference_adk_qat_global_s1_compile_v2 as candidate
import test_inference_adk_qat_global_small_compile as original_tests


class Admission(original_tests.Admission):
    def setUp(self):
        _,run=candidate.functions()
        replacement=patch.object(candidate.original,'run',run)
        replacement.start();self.addCleanup(replacement.stop)

    def test_outside_artifact_disk_rejected_before_docker(self):
        with tempfile.TemporaryDirectory() as temporary:
            calls=[]
            with self.assertRaises(AssertionError):
                self.invoke(Path(temporary),Path('/tmp/rejected_M32_stage1_compile'),calls=calls)
            self.assertEqual(calls,[])

    def test_exact_declaration_inverse_and_live_guard_rejection(self):
        source=inspect.getsource(candidate.original.worker)
        changed=candidate.worker_source(source)
        restored=changed.replace("'M32_S1_V512'","'M16_K16_V512'").replace('(32, 32, 4, 1)','(16, 16, 4, 1)')
        self.assertEqual(restored,source)
        worker,run=candidate.functions()
        self.assertIn('M32_S1_V512',worker.__code__.co_consts)
        self.assertEqual(run.__code__,candidate.original.run.__code__)
        self.assertEqual(run.__globals__['__file__'],candidate.__file__)
        with self.assertRaisesRegex(ValueError,'declaration changed'):
            candidate.worker_source(source.replace('(16, 16, 4, 1)','(16, 16, 4, 2)'))


if __name__=='__main__':
    temporary=Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/global_M32_S1_CPU_v678')
    temporary.mkdir(parents=True,exist_ok=True)
    tempfile.tempdir=str(temporary)
    unittest.main()
