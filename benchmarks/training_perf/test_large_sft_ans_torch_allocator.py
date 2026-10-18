from contextlib import nullcontext
import gc
from types import SimpleNamespace

import pytest

from benchmarks.training_perf import large_sft_ans_torch_allocator as allocator


def test_buffer_closes_accounting_and_releases_value_before_native_stream():
    releases = []

    class Value:
        def data_ptr(self): return 256
        def numel(self): return 17
        def __del__(self): releases.append('value')

    class Stream:
        def __del__(self): releases.append('stream')

    ledger = allocator.Ledger()
    buffer = allocator.Buffer(Value(), Stream(), ledger)
    assert buffer.ptr == 256 and ledger.report()['live_requested_bytes'] == 17
    del buffer
    gc.collect()
    assert ledger.live == 0 and ledger.peak == 17 and ledger.calls == 1
    assert releases == ['value','stream']


def test_callback_rejects_other_devices_streams_and_restores_after_failure():
    registered = []
    torch = SimpleNamespace(cuda=SimpleNamespace(device=lambda _: nullcontext(),
        current_stream=lambda _: SimpleNamespace(cuda_stream=0)))
    nvcomp = SimpleNamespace(set_device_allocator=registered.append)
    with pytest.raises(RuntimeError):
        with allocator.binding(torch, nvcomp, [3,0]) as proof:
            callback = registered[-1]
            for stream in (SimpleNamespace(device=6,ptr=0), SimpleNamespace(device=3,ptr=42)):
                with pytest.raises(AssertionError):
                    callback(64, stream)
            raise RuntimeError('closed worker failure')
    assert registered[-1] is None and proof['restored']
    assert proof['allocation_calls'] == proof['live_requested_bytes'] == 0
