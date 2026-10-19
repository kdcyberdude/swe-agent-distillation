"""CPU transport simulation: credits, byte counts, stream lifetimes and teardown."""
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
import ctypes
from itertools import count
from queue import Queue
from threading import Barrier, Event as CPUEvent, Lock, local
from types import SimpleNamespace

import pytest
import torch

from small_sft_cuda_ipc_wire import Wire


class Value:
    is_cuda = True
    def __init__(self, tensor, device):
        self.tensor, self.device, self.streams = tensor, SimpleNamespace(index=device), []
    def is_contiguous(self):return self.tensor.is_contiguous()
    def numel(self):return self.tensor.numel()
    def element_size(self):return self.tensor.element_size()
    def data_ptr(self):return self.tensor.data_ptr()
    def record_stream(self, stream):self.streams.append(stream)


def setup():
    state, log, ids, allocations, queues = local(), [], count(1), {}, {}
    lock = Lock()
    class Stream:
        def __init__(self, device):self.device, self.cuda_stream = device, next(ids)
        def wait_event(self, event):
            assert event.recorded
            log.append(('join', self.cuda_stream, event))
    defaults = {rank:Stream(rank) for rank in (0, 1)}
    class Event:
        def __init__(self):self.recorded = False
        def record(self, stream):
            self.recorded = True
            log.append(('record', stream.cuda_stream, self))
        def synchronize(self):
            assert self.recorded
            log.append(('sync', self))
    @contextmanager
    def stream(value):
        previous = getattr(state, 'streams', {})
        state.streams = {**previous, value.device:value}
        try:yield
        finally:state.streams = previous
    def current(device):return getattr(state, 'streams', {}).get(device, defaults[device])
    api = SimpleNamespace(tensor=torch.tensor, empty=torch.empty, int64=torch.int64,
        cuda=SimpleNamespace(Stream=Stream, Event=Event, stream=stream, current_stream=current,
            set_device=lambda device:setattr(state, 'device', device)))
    class Runtime:
        def device(self):return state.device
        def allocate(self, size):
            value = ctypes.create_string_buffer(size)
            pointer = ctypes.addressof(value)
            allocations[pointer] = dict(value=value, imports=0)
            return dict(pointer=pointer, allocated_bytes=size, handle=pointer.to_bytes(64, 'little'))
        def open(self, handle):
            pointer = int.from_bytes(handle, 'little')
            with lock:allocations[pointer]['imports'] += 1
            return pointer
        def close(self, pointer):
            with lock:allocations[pointer]['imports'] -= 1
            log.append(('close_import', pointer))
        def free(self, pointer):
            assert allocations[pointer]['imports'] == 0
            log.append(('free', pointer))
            del allocations[pointer]
        def copy(self, destination, source, size, stream):
            ctypes.memmove(destination, source, size)
            log.append(('copy', self.device(), stream, size))
    data_group, close_group = object(), object()
    barriers = {group:Barrier(2) for group in (data_group, close_group)}
    gathered = {group:{} for group in barriers}
    corrupt_ack = []
    def mailbox(src, dst, tag):
        with lock:return queues.setdefault((src, dst, tag), Queue())
    class Dist:
        def __init__(self, rank):self.rank = rank
        def get_rank(self):return self.rank
        def get_backend(self, group):return 'gloo'
        def all_gather_object(self, output, value, *, group):
            gathered[group][self.rank] = value
            barriers[group].wait(timeout=5)
            output[:] = [gathered[group][rank].copy() for rank in (0, 1)]
            if group is close_group and self.rank in corrupt_ack:
                output[1-self.rank]['peer_handle_sha256'] = 'wrong handle'
            barriers[group].wait(timeout=5)
        def isend(self, value, *, dst, group, tag):
            assert group is data_group and value.dtype == torch.int64 and value.numel() == 2
            done = CPUEvent()
            log.append(('send', self.rank, tag, value.tolist()))
            mailbox(self.rank, dst, tag).put((value.clone(), done))
            return SimpleNamespace(wait=lambda:done.wait(5))
        def irecv(self, value, *, src, group, tag):
            assert group is data_group and value.numel()*value.element_size() == 16
            def wait():
                payload, done = mailbox(src, self.rank, tag).get(timeout=5)
                value.copy_(payload)
                done.set()
                return True
            return SimpleNamespace(wait=wait)
    def construct(rank):
        state.device = rank
        return Wire(api, Dist(rank), data_group, close_group,
                    device=rank, peer=1-rank, capacity=8192, runtime=Runtime())
    with ThreadPoolExecutor(max_workers=2) as pool:wires = list(pool.map(construct, (0, 1)))
    return wires, log, allocations, corrupt_ack


def close(wires):
    def one(wire):
        try:wire.close()
        except Exception as error:return error
    with ThreadPoolExecutor(max_workers=2) as pool:return list(pool.map(one, wires))


@pytest.mark.parametrize('dtype', [torch.uint8, torch.float64])
def test_queued_bidirectional_bytes_credit_order_and_stream_lifetimes(dtype):
    wires, log, allocations, _ = setup()
    def run(rank):
        wire = wires[rank]
        for batch in range(2):
            sources = [Value((torch.arange(size) + 19*rank + 37*batch).to(dtype), rank)
                       for size in (17, 128, 1024)]
            destinations = [Value(torch.full((size+8,), -1, dtype=dtype)[:size], rank)
                            for size in (17, 128, 1024)]
            receives = [wire.receive(value) for value in destinations]
            sends = [wire.send(value) for value in sources]
            for request in receives+sends:assert request.wait()
            for source, destination in zip(sources, destinations):
                expected = (torch.arange(source.numel())+19*(1-rank)+37*batch).to(dtype)
                assert torch.equal(destination.tensor, expected)
                assert source.streams == [wire.send_stream]
                assert destination.streams == [wire.recv_stream]
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(run, (0, 1)))
    finally:errors = close(wires)
    assert errors == [None, None] and allocations == {}
    for rank, wire in enumerate(wires):
        reads = [row[2] for row in log if row[0] == 'record' and row[1] == wire.recv_stream.cuda_stream]
        credits = [row for row in log if row[:2] == ('send', rank) and row[2]%2 == 0]
        assert len(reads) == len(credits) == 6
        for previous, credit in zip(reads, credits[1:]):
            assert log.index(('sync', previous)) < log.index(credit)
        report = wire.receipt()
        assert report['sends'] == report['receives'] == report['completed_sends'] == report['completed_receives'] == 6
        assert report['CPU_control_bytes_sent'] == report['CPU_control_bytes_received'] == 192
        assert report['direct_peer_bytes'] == report['local_D2D_bytes'] == 2*(17+128+1024)*torch.empty((), dtype=dtype).element_size()
        assert report['progress_workers_closed'] and report['IPC']['allocated_live_bytes'] == report['IPC']['live_imports'] == 0
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('token', [[9, 8], [0, 7]])
def test_wrong_sequence_or_byte_count_rejected_before_copy(token):
    wires, log, _, _ = setup()
    def bad_receive(value, **kwargs):
        value.copy_(torch.tensor(token))
        return SimpleNamespace(wait=lambda:True)
    wires[0].dist.irecv = bad_receive
    with pytest.raises(AssertionError, match='sequence/byte-count mismatch'):
        wires[0].send(Value(torch.zeros(8, dtype=torch.uint8), 0)).wait()
    assert not any(row[0] == 'copy' for row in log)
    errors = close(wires)
    assert isinstance(errors[0], AssertionError) and errors[1] is None


def test_first_failure_still_drains_later_events_and_closes_imports_before_free():
    wires, log, allocations, _ = setup()
    failed, later = Future(), Future()
    failed.set_exception(ValueError('first copy failure'))
    later.set_result(SimpleNamespace(synchronize=lambda:log.append(('later_drained',))))
    wires[0].requests.extend((failed, later))
    errors = close(wires)
    assert isinstance(errors[0], ValueError) and errors[1] is None
    assert ('later_drained',) in log and allocations == {}
    last_close = max(index for index, row in enumerate(log) if row[0] == 'close_import')
    assert all(index > last_close for index, row in enumerate(log) if row[0] == 'free')


def test_bad_peer_close_ack_retains_export_instead_of_freeing_it():
    wires, _, allocations, corrupt_ack = setup()
    corrupt_ack.append(0)
    errors = close(wires)
    assert isinstance(errors[0], AssertionError) and errors[1] is None
    assert wires[0].receipt()['IPC']['allocated_live_bytes'] == 8192
    assert wires[0].receipt()['IPC']['live_imports'] == 0
    assert len(allocations) == 1
    # The simulation owns this retained allocation; production must keep it.
    wires[0].buffers.free_export(peer_closed=True)
