"""One IPC receive slot per GPU; Gloo carries 16-byte Ready/Done credits only."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
from threading import Lock

from small_sft_cuda_ipc import Buffers
from small_sft_head_pair_host_relay import Request


POLICY = 'current_device_IPC_D2D_one_slot_CPU_ready_done'


class Wire:
    def __init__(self, torch, dist, group, close_group, *, device, peer, capacity, runtime):
        assert group is not close_group and dist.get_backend(group) == dist.get_backend(close_group) == 'gloo'
        assert runtime.device() == device
        self.torch, self.dist, self.group, self.close_group = torch, dist, group, close_group
        self.rank, self.peer, self.runtime, self.capacity = device, peer, runtime, capacity
        self.buffers = Buffers(runtime, maximum_bytes=capacity)
        handle = self.buffers.allocate(capacity)
        descriptors = [None, None]
        dist.all_gather_object(descriptors, dict(rank=dist.get_rank(), handle=handle, capacity=capacity), group=group)
        remote, = [item for item in descriptors if item['rank'] == peer]
        assert remote['capacity'] == capacity
        self.peer_handle = remote['handle']
        self.buffers.open(self.peer_handle)
        self.send_stream, self.recv_stream = [torch.cuda.Stream(device=device) for _ in range(2)]
        self.submission_lock = Lock()
        self.requests, self.last_read = [], None
        self.sent = self.received = self.completed_send = self.completed_receive = 0
        self.control_sends = self.control_receives = self.peer_bytes = self.local_bytes = 0
        self.closed = False
        def initialize():
            torch.cuda.set_device(device)
            assert runtime.device() == device
        self.send_pool = ThreadPoolExecutor(max_workers=1, initializer=initialize)
        self.recv_pool = ThreadPoolExecutor(max_workers=1, initializer=initialize)

    def event(self):
        result = self.torch.cuda.Event()
        result.record(self.torch.cuda.current_stream(self.rank))
        return result

    def size(self, value):
        assert not self.closed and value.is_cuda and value.device.index == self.rank and value.is_contiguous()
        count = value.numel()*value.element_size()
        assert 0 < count <= self.capacity
        return count

    def message(self, send, sequence, count, tag):
        assert 0 <= tag < 2**31
        token = (self.torch.tensor([sequence, count], dtype=self.torch.int64, device='cpu') if send
                 else self.torch.empty(2, dtype=self.torch.int64, device='cpu'))
        assert token.device.type == 'cpu' and token.numel()*token.element_size() == 16
        with self.submission_lock:
            request = (self.dist.isend(token, dst=self.peer, group=self.group, tag=tag) if send
                       else self.dist.irecv(token, src=self.peer, group=self.group, tag=tag))
        assert request.wait()
        assert token.tolist() == [sequence, count], 'IPC sequence/byte-count mismatch'
        if send:self.control_sends += 1
        else:self.control_receives += 1

    def send(self, value):
        count = self.size(value)
        value.record_stream(self.send_stream)
        produced, sequence = self.event(), self.sent
        self.sent += 1
        def send():
            # The closure retains the source even while waiting for a credit.
            self.message(False, sequence, count, sequence*2)
            with self.torch.cuda.stream(self.send_stream):
                self.send_stream.wait_event(produced)
                self.runtime.copy(self.buffers.imported, value.data_ptr(), count, self.send_stream.cuda_stream)
                done = self.event()
            done.synchronize()
            self.message(True, sequence, count, sequence*2+1)
            self.peer_bytes += count
            self.completed_send += 1
            return done
        future = self.send_pool.submit(send)
        self.requests.append(future)
        return Request(self, future, False)

    def receive(self, value):
        count = self.size(value)
        # Raw ctypes copies bypass PyTorch's automatic lifetime tracking.
        value.record_stream(self.recv_stream)
        consumer, sequence = self.event(), self.received
        self.received += 1
        def receive():
            if self.last_read is not None:
                self.last_read.synchronize()
            self.message(True, sequence, count, sequence*2)
            self.message(False, sequence, count, sequence*2+1)
            with self.torch.cuda.stream(self.recv_stream):
                self.recv_stream.wait_event(consumer)
                self.runtime.copy(value.data_ptr(), self.buffers.owned['pointer'], count, self.recv_stream.cuda_stream)
                done = self.event()
            self.last_read = done
            self.local_bytes += count
            self.completed_receive += 1
            return done
        future = self.recv_pool.submit(receive)
        self.requests.append(future)
        return Request(self, future, True)

    def close(self):
        failure = None
        try:
            self.send_pool.shutdown(wait=True)
            self.recv_pool.shutdown(wait=True)
            for future in self.requests:
                try:future.result().synchronize()
                except Exception as error:
                    if failure is None:failure = error
            try:self.buffers.close_import()
            except Exception as error:
                if failure is None:failure = error
            acknowledgements = [None, None]
            self.dist.all_gather_object(acknowledgements, dict(rank=self.dist.get_rank(),
                live_imports=self.buffers.receipt()['live_imports'],
                peer_handle_sha256=hashlib.sha256(self.peer_handle).hexdigest()), group=self.close_group)
            remote, = [item for item in acknowledgements if item['rank'] == self.peer]
            peer_closed = remote['live_imports'] == 0 and remote['peer_handle_sha256'] == hashlib.sha256(self.buffers.owned['handle']).hexdigest()
            self.buffers.free_export(peer_closed=peer_closed)
        finally:
            self.closed = True
        if failure is not None:raise failure

    def receipt(self):
        return dict(policy=POLICY, sends=self.sent, receives=self.received,
            completed_sends=self.completed_send, completed_receives=self.completed_receive,
            CPU_control_sends=self.control_sends, CPU_control_receives=self.control_receives,
            CPU_control_bytes_sent=16*self.control_sends, CPU_control_bytes_received=16*self.control_receives,
            direct_peer_bytes=self.peer_bytes, local_D2D_bytes=self.local_bytes,
            progress_workers_closed=self.closed, IPC=self.buffers.receipt())
