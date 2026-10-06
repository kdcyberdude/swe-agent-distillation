"""Regression for released creator views retained by Torch consumers."""
import fcntl
import gc
import os
from pathlib import Path
import sys
import unittest
import weakref

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'orchestration'))
import shared_frozen_memfd_backing_v2 as backing


class CreatorLifetimeTests(unittest.TestCase):
    def setUp(self):
        self.assertEqual(os.environ.get('CUDA_VISIBLE_DEVICES'), '')
        self.assertFalse(torch.cuda.is_initialized())

    def make(self):
        return backing.FrozenMemfdBacking({'dense': 32, 'packed': 16},
            {'weight': ('dense', 0, 16), 'q': ('packed', 0, 16)})

    def test_released_creator_retained_by_torch_blocks_seal_and_close(self):
        result = self.make()
        view = result.creator_view('weight')
        view[:] = bytes(range(16))
        retained = weakref.ref(view)
        values = torch.frombuffer(view, dtype=torch.uint8)
        view.release(); del view
        self.assertIsNotNone(retained())
        for operation in (result.seal, result.close):
            with self.assertRaisesRegex(BufferError, 'Creator views'): operation()
            self.assertFalse(result._writable['dense'].closed)
            self.assertEqual(fcntl.fcntl(result.fileno('dense'), backing.GET_SEALS), 0)
        self.assertEqual(values.tolist(), list(range(16)))
        del values; gc.collect()
        self.assertIsNone(retained())
        result.seal()
        reader = result.readonly_view('weight')
        self.assertEqual(bytes(reader), bytes(range(16)))
        reader.release(); del reader
        result.close()
        self.assertFalse(torch.cuda.is_initialized())

    def test_released_creator_owner_must_die_even_without_consumer(self):
        result = self.make()
        view = result.creator_view('q')
        view.release()
        with self.assertRaises(BufferError): result.seal()
        with self.assertRaises(BufferError): result.close()
        del view; gc.collect()
        result.seal()
        result.close(); result.close()


if __name__ == '__main__':
    unittest.main()
