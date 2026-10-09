"""Prepared-only, bounded packed-buffer prefetch; never decode a layer ahead."""
import os
import threading

MAX_PENDING_BYTES = 300386016


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


class OneAhead:
    def __init__(self, owner, resident, descriptors, events, torch_module, dist_module):
        self.owner, self.resident, self.descriptors = owner, resident, descriptors
        self.events, self.torch, self.dist = events, torch_module, dist_module
        self.stream = torch_module.cuda.Stream(device=owner.device)
        self.pending = None
        self.enabled = False
        self.seen_pre = set()
        self.issue_thread = None
        self.ledger = []
        self.max_pending_bytes = 0
        require(owner.expected is None and set(owner.entries) == {4, 5},
                'Constructor requires the admitted idle two-layer topology')

    def begin_case(self, enabled):
        require(self.owner.phase == 'idle' and self.owner.current is None
                and not self.owner.full and self.pending is None and self.owner.expected is None,
                'Case boundary retained a layer/packet or active schedule')
        self.enabled, self.seen_pre, self.issue_thread = enabled, set(), None

    def _record_issue(self, layer, asynchronous, size):
        thread = threading.get_ident()
        require(self.issue_thread in (None, thread), 'Collective issue thread changed within backward')
        self.issue_thread = thread
        self.ledger.append({'layer': layer, 'asynchronous': asynchronous,
            'bytes': size, 'thread': thread, 'case': len(self.ledger) // 2})

    def acquire_packet(self, layer, local, world):
        require(world == 6, 'The admitted world has six ranks')
        require(self.owner.expected == [5, 4], 'Only the actual admitted active backward schedule')
        compute = self.torch.cuda.current_stream()
        if self.pending is not None:
            cell = self.pending
            require(self.enabled and cell['layer'] == layer, 'Wrong or disabled pending packet')
            require(local is self.resident[layer], 'Resident source identity changed')
            compute.wait_event(cell['ready'])
            packet = cell['buffer']
            packet.record_stream(compute)
            self.pending = None  # The acquired local owns it until decode has been enqueued.
            self.events.append({'event': 'packed_prefetch_consume', 'layer': layer,
                'bytes': packet.numel(), 'readiness_wait_enqueued': True})
            return packet
        require(not self.enabled or layer == 5, 'Enabled next-layer entry missed its prefetch')
        packet = local.new_empty(world * local.numel())
        self._record_issue(layer, False, packet.numel())
        self.dist.all_gather_into_tensor(packet, local)
        return packet

    def after_fsdp_pre_backward(self, layer):
        require(self.owner.expected == [5, 4], 'Actual FSDP boundary lacks the admitted active schedule')
        require(layer not in self.seen_pre, 'Duplicate actual layer FSDP pre-backward boundary')
        self.seen_pre.add(layer)
        require(self.owner.phase == 'training' and self.owner.current == layer,
                'Prefetch seam did not follow current decoded-layer acquisition')
        self.events.append({'event': 'packed_prefetch_post_fsdp_pre_backward', 'layer': layer})
        if not self.enabled or layer != 5:
            return
        require(self.pending is None and self.owner.cursor == 1
                and self.owner.expected[self.owner.cursor] == 4, 'Next-layer schedule changed')
        local = self.resident[4]
        size = 6 * local.numel()
        require(0 < size <= MAX_PENDING_BYTES, 'Pending compressed packet exceeds its bound')
        compute = self.torch.cuda.current_stream()
        self.stream.wait_stream(compute)
        with self.torch.cuda.stream(self.stream):
            packet = local.new_empty(size)
            local.record_stream(self.stream)
            self._record_issue(4, True, size)
            work = self.dist.all_gather_into_tensor(packet, local, async_op=True)
            # Default WorkNCCL.wait enqueues the CURRENT stream's dependency.
            # Call it here before any later FSDP process-group collective.
            work.wait()
            ready = self.torch.cuda.Event()
            ready.record(self.stream)
        self.pending = {'layer': 4, 'buffer': packet, 'work': work, 'ready': ready}
        self.max_pending_bytes = max(self.max_pending_bytes, size)
        self.events.append({'event': 'packed_prefetch_issue', 'layer': 4, 'bytes': size,
            'after_original_fsdp_pre_backward': 5, 'work_wait_stream': int(self.stream.cuda_stream)})

    def close(self):
        require(self.pending is None and self.owner.phase == 'idle'
                and self.owner.current is None and not self.owner.full, 'Closure retained a layer/packet')
        self.stream.synchronize()  # Outside every timing interval; final rank synchronize already ran.
        return {'maximum_pending_compressed_bytes': self.max_pending_bytes,
            'pending_packets_after_close': 0, 'issue_ledger': self.ledger,
            'decoded_dense_layers_ahead': 0}


def validate_environment():
    require(os.environ.get('NCCL_LAUNCH_ORDER_IMPLICIT') == '1', 'Explicit implicit launch ordering required')
    require(os.environ.get('NCCL_LAUNCH_RACE_FATAL') == '1', 'NCCL launch-race failure guard required')
    require(os.environ.get('TORCH_NCCL_BLOCKING_WAIT', '0') == '0', 'Blocking Work.wait prevents this overlap experiment')
