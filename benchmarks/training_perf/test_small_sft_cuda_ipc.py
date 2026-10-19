"""IPC ABI bytes, physical accounting and importer-before-exporter lifetime."""
import ctypes as C
from types import SimpleNamespace

import pytest
import torch

import small_sft_cuda_ipc as candidate


def test_binary_handle_and_by_value_ffi_preserve_embedded_zero_bytes(monkeypatch):
    raw = bytes(range(64))
    assert len(bytes(candidate.Handle.from_buffer_copy(raw))) == 64
    observed = []
    class Function:
        def __init__(self, name):self.name = name
        def __call__(self, *args):
            if self.name == 'cudaIpcOpenMemHandle':
                out, handle, flags = args
                assert isinstance(handle, candidate.Handle) and bytes(handle) == raw and flags == 1
                C.cast(out, C.POINTER(C.c_void_p))[0] = 0x4000
            elif self.name == 'cudaMemcpyAsync':observed.append(args)
            return 0
    class Library:
        def __init__(self):self.functions = {}
        def __getattr__(self, name):return self.functions.setdefault(name, Function(name))
    monkeypatch.setattr(candidate.C, 'CDLL', lambda path:Library())
    runtime = candidate.Runtime('CPU-fake-only')
    assert runtime.open(raw) == 0x4000
    runtime.copy(0x4000, 0x8000, 64, 19)
    assert observed == [(0x4000, 0x8000, 64, 3, 19)]
    assert runtime.lib.cudaIpcOpenMemHandle.argtypes[1] is candidate.Handle
    assert not torch.cuda.is_initialized()


def runtimes():
    storage, calls = {}, []
    class Runtime:
        def __init__(self, device):self.device = device
        def allocate(self, size):
            pointer = len(storage)+1
            storage[pointer] = dict(owner=self.device, readers=0, live=True)
            return dict(pointer=pointer, allocated_bytes=candidate.ALIGNMENT,
                        handle=pointer.to_bytes(8, 'little')+bytes(56))
        def open(self, handle):
            pointer = int.from_bytes(handle[:8], 'little')
            assert storage[pointer]['owner'] != self.device and storage[pointer]['live']
            storage[pointer]['readers'] += 1
            calls.append(('open', self.device, pointer))
            return pointer
        def close(self, pointer):
            assert storage[pointer]['readers'] > 0
            storage[pointer]['readers'] -= 1
            calls.append(('close', self.device, pointer))
        def free(self, pointer):
            assert storage[pointer]['readers'] == 0 and storage[pointer]['live']
            storage[pointer]['live'] = False
            calls.append(('free', self.device, pointer))
    return [Runtime(0), Runtime(1)], storage, calls


def test_two_peers_account_full_allocation_and_close_imports_before_free():
    runtime, storage, calls = runtimes()
    buffers = [candidate.Buffers(value, candidate.ALIGNMENT) for value in runtime]
    handles = [value.allocate(4096) for value in buffers]
    for i, value in enumerate(buffers):value.open(handles[1-i])
    assert all(value.receipt()['allocated_live_bytes'] == candidate.ALIGNMENT for value in buffers)
    with pytest.raises(AssertionError, match='acknowledgement'):buffers[0].free_export(peer_closed=False)
    for value in buffers:value.close_import()
    for value in buffers:value.free_export(peer_closed=True)
    assert [value[0] for value in calls] == ['open', 'open', 'close', 'close', 'free', 'free']
    assert all(not entry['live'] and entry['readers'] == 0 for entry in storage.values())
    for value in buffers:
        report = value.receipt()
        assert report['allocated_live_bytes'] == report['live_imports'] == 0
        assert report['imports_opened'] == report['imports_closed'] == report['allocations_freed'] == 1


def test_failed_close_keeps_mapping_owned_and_blocks_export_free():
    runtime, storage, _ = runtimes()
    first, second = [candidate.Buffers(value, candidate.ALIGNMENT) for value in runtime]
    a, b = first.allocate(4096), second.allocate(4096)
    first.open(b)
    second.open(a)
    original = runtime[0].close
    def fail(pointer):raise RuntimeError('close failed')
    runtime[0].close = fail
    with pytest.raises(RuntimeError, match='close failed'):first.close_import()
    assert first.receipt()['live_imports'] == 1 and first.receipt()['imports_closed'] == 0
    with pytest.raises(AssertionError, match='acknowledgement'):first.free_export(peer_closed=True)
    runtime[0].close = original
    first.close_import();second.close_import()
    first.free_export(peer_closed=True);second.free_export(peer_closed=True)


def test_failed_import_does_not_create_an_untracked_live_mapping():
    runtime, _, _ = runtimes()
    value = candidate.Buffers(runtime[0], candidate.ALIGNMENT)
    value.allocate(4096)
    runtime[0].open = lambda handle:(_ for _ in ()).throw(RuntimeError('open failed'))
    with pytest.raises(RuntimeError, match='open failed'):value.open(bytes(64))
    assert value.receipt()['live_imports'] == value.receipt()['imports_opened'] == 0
    with pytest.raises(AssertionError, match='acknowledgement'):value.free_export(peer_closed=False)
    value.free_export(peer_closed=True)


def test_over_cap_physical_allocation_rolls_back_before_handle_is_published():
    freed = []
    runtime = SimpleNamespace(allocate=lambda size:dict(pointer=17, allocated_bytes=2*candidate.ALIGNMENT, handle=bytes(64)),
                              free=lambda pointer:freed.append(pointer))
    value = candidate.Buffers(runtime, candidate.ALIGNMENT)
    with pytest.raises(MemoryError, match='Physical CUDA allocation'):value.allocate(4096)
    assert freed == [17] and value.owned is None
    assert value.receipt()['allocated_peak_bytes'] == 2*candidate.ALIGNMENT
