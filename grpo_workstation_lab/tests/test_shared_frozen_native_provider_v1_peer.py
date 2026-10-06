"""Two narrow integration/lifetime checks for the unwired provider."""
import gc
import json
import mmap
import os
from pathlib import Path
import sys
import tempfile
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_shared_frozen_native_provider_v1 as fixtures
provider = fixtures.provider


class ProviderPeerChecks(unittest.TestCase):
    def tearDown(self):
        self.assertFalse(torch.cuda.is_initialized())
        self.assertFalse(torch.distributed.is_initialized())

    def test_sorted_JSON_roundtrip_preserves_original_layout(self):
        self.assertEqual(os.environ.get('CUDA_VISIBLE_DEVICES'), '')
        specs, header = fixtures.actual_header_meta_specs()
        plan = provider.layout_from_original_specs(specs, header)
        restored = json.loads(json.dumps(plan, sort_keys=True))
        self.assertEqual(provider._checked_plan(restored), plan)

    def test_released_readonly_owner_retained_by_tensor_blocks_unmap(self):
        with tempfile.TemporaryFile() as handle:
            handle.write(bytes(12)); handle.flush()
            reader = provider.ReadonlySharedProvider.__new__(provider.ReadonlySharedProvider)
            reader.plan = {'layout': {'fixture': ('dense', 0, 12)},
                'descriptors': {'fixture': {'dtype': 'bfloat16', 'shape': [2, 3], 'stride': [3, 1]}}}
            reader._maps = {'dense': mmap.mmap(handle.fileno(), 12, access=mmap.ACCESS_READ)}
            reader._views, reader._fds = [], []
            values = reader._view('fixture')
            view = reader._views[0]()
            view.release(); del view
            with self.assertRaisesRegex(ValueError, 'consumers'): reader.close()
            self.assertFalse(reader._maps['dense'].closed)
            self.assertTrue(torch.equal(values, torch.zeros_like(values)))
            del values; gc.collect(); reader.close()


if __name__ == '__main__': unittest.main()
