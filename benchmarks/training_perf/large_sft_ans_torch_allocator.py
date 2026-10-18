"""Worker-scoped native codec allocations in the Torch allocator budget.

Only the explicitly selected device and current compute stream are allowed.
The buffer retains the native stream handle until after its Torch value dies.
This does not qualify library allocations that bypass its registered callback.
"""
from contextlib import contextmanager


class Ledger:
    def __init__(self):
        self.live = self.peak = self.calls = 0
        self.streams = set()

    def acquire(self, count):
        self.calls += 1
        self.live += count
        self.peak = max(self.peak, self.live)

    def release(self, count):
        assert self.live >= count > 0
        self.live -= count

    def report(self):
        return dict(allocation_calls=self.calls, live_requested_bytes=self.live,
            peak_live_requested_bytes=self.peak, device_streams=sorted(self.streams))


class Buffer:
    def __init__(self, value, stream, ledger):
        self.value, self.stream_handle, self.ledger = value, stream, ledger
        self.ptr = value.data_ptr()
        self.count = value.numel()
        ledger.acquire(self.count)

    def __del__(self):
        self.ledger.release(self.count)
        del self.value
        del self.stream_handle


class Allocator:
    def __init__(self, torch, devices, ledger):
        assert devices == [3,0]
        self.torch, self.devices, self.ledger = torch, devices, ledger

    def __call__(self, count, stream):
        assert type(count) is int and count > 0
        device, pointer = int(stream.device), int(stream.ptr)
        assert device in self.devices, 'Native codec requested an unselected device'
        torch = self.torch
        with torch.cuda.device(device):
            current = torch.cuda.current_stream(device)
            assert current.cuda_stream == pointer, 'Native codec allocation is on another stream'
            value = torch.empty(count, device=torch.device('cuda', device), dtype=torch.uint8)
        assert value.data_ptr()%256 == 0
        self.ledger.streams.add((device, pointer))
        return Buffer(value, stream, self.ledger)


@contextmanager
def binding(torch, nvcomp, devices):
    ledger = Ledger()
    allocator = Allocator(torch, devices, ledger)
    proof = dict(restored=False)
    nvcomp.set_device_allocator(allocator)
    try:
        yield proof
    finally:
        nvcomp.set_device_allocator(None)
        proof.update(ledger.report(), restored=True,
            scope='Callback allocations only. Torch owns their bytes and original compute-stream reuse. Native stream owner outlives the Torch value. Bypassed internal allocations and full-model storage require a separate actual inventory.')
