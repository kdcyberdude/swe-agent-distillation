"""Independent creator-alias refusal; never access a tensor after attempted unmap."""
import gc
from pathlib import Path
import sys
import unittest
import weakref

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'orchestration'))
import shared_frozen_memfd_backing_v1 as backing


class CreatorOwnerLifetimePeer(unittest.TestCase):
    def test_released_creator_torch_owner_must_block_seal_and_close(self):
        for operation in ('seal', 'close'):
            with self.subTest(operation=operation):
                result = backing.FrozenMemfdBacking({'dense': 32, 'packed': 16},
                    {'weight': ('dense', 0, 16), 'q': ('packed', 0, 8)})
                view = result.creator_view('weight')
                view[:] = bytes(range(16))
                reference = weakref.ref(view)
                tensor = torch.frombuffer(view, dtype=torch.uint8)
                view.release(); del view
                try:
                    self.assertIsNotNone(reference())
                    with self.assertRaises(BufferError):
                        getattr(result, operation)()
                finally:
                    # Never read/write this tensor after the attempted operation.
                    del tensor; gc.collect()
                    result.close()
                self.assertFalse(torch.cuda.is_initialized())


if __name__ == '__main__':
    unittest.main()
