"""Group a source's paired send/receive without changing frozen MLP execution."""
from collections import Counter
import inspect

try:
    from . import small_sft_selective_schedule as parent
except ImportError:
    import small_sft_selective_schedule as parent


class Joined:
    def __init__(self, works=None):
        self.works = works

    def wait(self):
        assert self.works
        for work in self.works:
            work.wait()


class Wire:
    def __init__(self, dist, rank):
        self.real, self.source = dist, rank in (2, 3, 4)
        self.pending = None
        self.initial_pair_barriers = 0
        self.batches = self.packets = 0
        self.first_batch_packets = None
        self.work_counts = Counter()

    def __getattr__(self, name):
        return getattr(self.real, name)

    def batch(self, packets):
        ops = [self.real.P2POp(getattr(self.real, kind), tensor, peer, group)
               for kind, tensor, peer, group in packets]
        works = self.real.batch_isend_irecv(ops)
        assert works
        self.batches += 1
        self.packets += len(packets)
        if self.first_batch_packets is None:
            self.first_batch_packets = len(packets)
        self.work_counts[len(works)] += 1
        return works

    def isend(self, tensor, *, dst, group):
        assert self.pending is None
        if not self.source:
            return Joined(self.batch([('isend', tensor, dst, group)]))
        joined = Joined()
        self.pending = (tensor, dst, group, joined)
        return joined

    def irecv(self, tensor, *, src, group):
        if not self.source:
            assert self.pending is None
            return Joined(self.batch([('irecv', tensor, src, group)]))
        assert self.pending is not None
        outgoing, dst, send_group, joined = self.pending
        assert src == dst and send_group is group
        joined.works = self.batch([('isend', outgoing, dst, group), ('irecv', tensor, src, group)])
        self.pending = None
        return joined

    def receipt(self):
        assert self.pending is None
        return dict(source=self.source, batches=self.batches, packets=self.packets,
                    first_batch_packets=self.first_batch_packets,
                    initial_pair_barriers=self.initial_pair_barriers,
                    returned_work_counts=dict(self.work_counts), pending_source_sends=0,
                    scope='One symmetric pair barrier during warmup initializes NCCL before asymmetric P2P batches. Source send and receive share one batch; receivers use singleton batches. Every returned Work is waited at original wait sites; persistent banks, packet order/bytes, own/peer math and native DDP unchanged.')


def transport(original):
    class PeerMLP(original):
        def __init__(self, torch, dist, rank, rows):
            self.batch_wire = Wire(dist, rank)
            super().__init__(torch, self.batch_wire, rank, rows)
            # Lazy first batches with different packet counts fail NCCL bootstrap.
            # All six ranks construct all groups, then initialize their own pair.
            dist.barrier(group=self.group)
            self.batch_wire.initial_pair_barriers = 1

        def receipt(self):
            result = super().receipt()
            result['batched_peer'] = self.batch_wire.receipt()
            return result
    return PeerMLP


def build():
    private = parent.build()
    original_load = private.load

    def selected(path, name):
        bank = original_load(path, name)
        if path.name == 'small_sft_util50_bank12_binding.py':
            original_bank_load = bank.original_load

            def bank_load(path, name):
                core = original_bank_load(path, name)
                if path.name == 'small_sft_util50_peer_bank.py':
                    core.PeerMLP = transport(core.PeerMLP)
                return core
            bank.original_load = bank_load
        return bank
    private.load = selected
    return private


scope = {**vars(parent), 'build': build}
exec(compile(inspect.getsource(parent.binding.__wrapped__), __file__+':binding', 'exec'), scope)
binding = scope['binding']
