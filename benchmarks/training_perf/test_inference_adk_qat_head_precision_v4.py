"""Complete head-capture CPU controls, including selected-token association."""
import argparse
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

import test_inference_adk_qat_head_precision_v3 as original


class HeadControls(original.HeadControls):
    def test_inconsistent_selected_token_is_rejected_and_capture_retained(self):
        with tempfile.TemporaryDirectory() as temporary:
            processor = original.Processor()
            processor.value[0, 0] = 0
            worker = self.extension(processor, Path(temporary) / 'capture')
            head = NS(weight=NS(is_cuda=True, dtype=torch.bfloat16, shape=(262144, 1536)))
            hidden = torch.ones((1, 1536), dtype=torch.bfloat16)
            worker.begin_head_capture('case0')
            with patch.object(torch.Tensor, 'is_cuda', property(lambda tensor: True)):
                self.assertIs(processor(head, hidden), processor.value)
            with self.assertRaises(AssertionError):
                worker.end_head_capture(0)
            self.assertIsNone(worker._head_tag)
            self.assertIs(processor.head_dtype, torch.bfloat16)
            self.assertTrue((Path(temporary) / 'capture/case0.safetensors').is_file())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    fixtures = args.output / 'fixtures'
    fixtures.mkdir()
    tempfile.tempdir = str(fixtures)
    assert not torch.cuda.is_initialized()
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(HeadControls))
    assert not torch.cuda.is_initialized()
    (args.output / 'completion.json').write_text(json.dumps(dict(passed=result.wasSuccessful(), tests=result.testsRun,
        errors=len(result.errors), failures=len(result.failures), GPU_initialized=False,
        native_imports_and_CUDA_tensor_guard_mocked=True), indent=2) + '\n')
    raise SystemExit(0 if result.wasSuccessful() else 1)
