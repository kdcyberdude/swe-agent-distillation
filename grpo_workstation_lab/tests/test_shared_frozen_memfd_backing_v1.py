"""Small CPU fixtures for anonymous backing immutability and lifetime."""
import errno
import fcntl
import gc
import mmap
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import warnings

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'orchestration'))
import shared_frozen_memfd_backing_v1 as backing


class FrozenBackingTests(unittest.TestCase):
    def setUp(self):
        self.assertEqual(os.environ.get('CUDA_VISIBLE_DEVICES'), '')
        self.assertFalse(torch.cuda.is_initialized())

    def make(self):
        result = backing.FrozenMemfdBacking({'dense': 32, 'packed': 16},
            {'weight': ('dense', 0, 16), 'q': ('packed', 0, 8), 'scales': ('packed', 8, 8)})
        for name, value in [('weight', bytes(range(16))), ('q', b'packed-q'), ('scales', b'scales!!')]:
            view = result.creator_view(name)
            view[:] = value
            view.release()
        return result

    def test_publication_is_sealed_readonly_and_has_no_path_copy(self):
        result = self.make()
        try:
            with self.assertRaises(ValueError): result.readonly_view('weight')
            result.seal()
            for region, size in result.lengths.items():
                fd = result.fileno(region)
                self.assertEqual(os.fstat(fd).st_size, size)
                self.assertEqual(fcntl.fcntl(fd, backing.GET_SEALS) & backing.REQUIRED_SEALS,
                    backing.REQUIRED_SEALS)
                self.assertIn('memfd:grpo-frozen-', os.readlink(f'/proc/self/fd/{fd}'))
                with self.assertRaises(OSError): os.write(fd, b'x')
                with self.assertRaises(OSError): os.ftruncate(fd, size + 1)
                with self.assertRaises(OSError): os.ftruncate(fd, size - 1)
                with self.assertRaises(OSError): mmap.mmap(fd, size, access=mmap.ACCESS_WRITE)
            view = result.readonly_view('q')
            self.assertTrue(view.readonly)
            self.assertEqual(bytes(view), b'packed-q')
            with self.assertRaises(TypeError): view[0] = 0
            view.release(); del view
            with self.assertRaises(ValueError): result.creator_view('q')
        finally:
            result.close()

    def test_live_creator_alias_refuses_publication_and_can_be_released(self):
        result = self.make()
        alias = result.creator_view('scales')
        try:
            with self.assertRaises(BufferError): result.seal()
            with self.assertRaises(ValueError): result.readonly_view('q')
            self.assertEqual(fcntl.fcntl(result.fileno('dense'), backing.GET_SEALS), 0)
            alias.release(); del alias
            result.seal()
        finally:
            result.close()

    def test_external_shared_writable_mapping_blocks_kernel_seal(self):
        result = self.make()
        external = mmap.mmap(result.fileno('packed'), 16, access=mmap.ACCESS_WRITE)
        try:
            with self.assertRaises(OSError) as caught: result.seal()
            self.assertEqual(caught.exception.errno, errno.EBUSY)
            with self.assertRaises(ValueError): result.readonly_view('weight')
            external.close()
            result.seal()
        finally:
            external.close()
            result.close()

    def test_numpy_consumer_keeps_mapping_alive(self):
        result = self.make(); result.seal()
        view = result.readonly_view('weight')
        values = np.frombuffer(view, dtype=np.uint8)
        del view
        self.assertFalse(values.flags.writeable)
        self.assertEqual(values.tolist(), list(range(16)))
        with self.assertRaises(ValueError): values[0] = 255
        with self.assertRaises(BufferError): result.close()
        del values; gc.collect()
        result.close(); result.close()

    def test_torch_consumer_retains_even_released_buffer_owner(self):
        result = self.make(); result.seal()
        view = result.readonly_view('weight')
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', UserWarning)  # Torch permits writes; this fixture only reads.
            values = torch.frombuffer(view, dtype=torch.uint8)
        view.release(); del view
        self.assertEqual(values.tolist(), list(range(16)))
        with self.assertRaises(BufferError): result.close()
        del values; gc.collect()
        result.close()
        self.assertFalse(torch.cuda.is_initialized())

    def test_invalid_lengths_and_layout_refuse_before_any_allocation(self):
        lengths = {'dense': 32, 'packed': 16}
        layout = {'weight': ('dense', 0, 16), 'q': ('packed', 0, 8)}
        bad_cases = [({'dense': backing.MAX_BYTES['dense'] + 1, 'packed': 16}, layout),
            ({'dense': 32, 'packed': backing.MAX_BYTES['packed'] + 1}, layout),
            ({'dense': 0, 'packed': 16}, layout), ({'dense': True, 'packed': 16}, layout),
            ({'dense': 32}, layout), (lengths, {'weight': ('dense', 30, 16), 'q': ('packed', 0, 8)}),
            (lengths, {'weight': ('dense', 0, 16)}),
            (lengths, {'weight': ('other', 0, 16), 'q': ('packed', 0, 8)})]
        with patch.object(backing.os, 'memfd_create') as allocate:
            for size, entries in bad_cases:
                with self.subTest(size=size, entries=entries):
                    with self.assertRaises(ValueError): backing.FrozenMemfdBacking(size, entries)
            allocate.assert_not_called()


if __name__ == '__main__':
    unittest.main()
