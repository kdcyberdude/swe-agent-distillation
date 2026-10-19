import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import inference_adk_31b_long_context_audit_v2 as successor


class Successor(unittest.TestCase):
    def test_no_gpu_ownership(self):
        with tempfile.TemporaryDirectory() as d,patch.dict('os.environ',{'CUDA_VISIBLE_DEVICES':'GPU-owned'}):
            with self.assertRaises(ValueError):successor.run(Path(d)/'never')
            self.assertFalse((Path(d)/'never').exists())

    def test_owned_receipt_wait_is_finite(self):
        with tempfile.TemporaryDirectory() as d,patch.dict('os.environ',{'CUDA_VISIBLE_DEVICES':''}),patch.object(successor,'RECEIPT',Path(d)/'missing'):
            ticks=iter((0,3501))
            with self.assertRaises(TimeoutError):successor.run(Path(d)/'timeout',clock=lambda:next(ticks),sleep=lambda _:None)

    def test_closed_failed_screen_not_promoted_or_restarted(self):
        with tempfile.TemporaryDirectory() as d,patch.dict('os.environ',{'CUDA_VISIBLE_DEVICES':''}):
            receipt=Path(d)/'receipt.json';receipt.write_text('{}')
            with patch.object(successor,'RECEIPT',receipt),patch.object(successor.runpy,'run_path',lambda _:dict(audit=lambda:dict(short_screen_passed=False))):
                successor.run(Path(d)/'closed')
            report=json.loads((Path(d)/'closed/completion.json').read_text())
            self.assertFalse(report['short_screen_passed']);self.assertFalse(report['sustained_50pct_qualified'])
            self.assertEqual(report['GPU_successors_admitted'],0)


if __name__=='__main__':unittest.main()
