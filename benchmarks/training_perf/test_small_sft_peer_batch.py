"""Paired P2P batches preserve the full weighted chain and all Work completions."""
import importlib.util
import inspect
from pathlib import Path
from types import SimpleNamespace

import pytest

from benchmarks.training_perf import small_sft_peer_batch as candidate
from benchmarks.training_perf import test_small_sft_async_peer_forward as previous

HERE = Path(__file__).resolve().parent


class Once:
    def __init__(self, works):
        self.works, self.done = works, False

    def wait(self):
        if not self.done:
            for work in self.works:
                work.wait()
            self.done = True


class BatchedDist(previous.Dist):
    coalesced = True

    def __init__(self, *args):
        super().__init__(*args)
        self.barriers = []

    def barrier(self, *, group):
        self.barriers.append(group)

    @staticmethod
    def P2POp(op, tensor, peer, group):
        return SimpleNamespace(op=op, tensor=tensor, peer=peer, group=group)

    def batch_isend_irecv(self, ops):
        requests = [op.op(op.tensor, **{('dst' if op.op.__name__ == 'isend' else 'src'):op.peer},
                          group=op.group) for op in ops]
        # Actual NCCL may return one coalesced Work, other backends one per packet.
        return [Once(requests)] if self.coalesced else [Once([r]) for r in requests]


@pytest.mark.parametrize('coalesced', [False, True])
def test_three_layers_two_updates_keep_weighted_vjp_and_retained_outputs(monkeypatch, coalesced):
    monkeypatch.setattr(BatchedDist, 'coalesced', coalesced)
    source = inspect.getsource(previous.test_three_layers_two_updates_keep_weighted_gradients_and_only_final_flush)
    edits = [
        ('assert peers[r].flushes == update+(i == 2)', 'assert peers[r].batch_wire.pending is None'),
        ("'peer', 'service'", "'peer', 'owner'"),
        ("['async_peer_forward']['pending_layers']", "['batched_peer']['pending_source_sends']"),
        ('assert peers[2].service is None', 'assert peers[2].batch_wire.pending is None'),
        ("assert fences == [('service', 'owner'), ('owner', 'service')]*2", 'assert fences == []'),
        ("assert len(records) == 6 and all(s.kind == 'owner' for t, s in records)",
         "assert records == []\n    for rank,p in peers.items():\n        receipt=p.receipt()['batched_peer']\n        assert receipt['initial_pair_barriers']==1 and p.batch_wire.real.barriers==[(0,2)]\n        assert receipt['packets']==24 and receipt['batches']==(12 if rank==2 else 24)\n        assert receipt['first_batch_packets']==(2 if rank==2 else 1)\n        assert receipt['returned_work_counts']=={2 if rank==2 and not coalesced else 1:receipt['batches']}"),
    ]
    for before, after in edits:
        if before == "'peer', 'service'":
            assert source.count(before) == 3
        else:
            assert source.count(before) == 1
        source = source.replace(before, after)
    namespace = {**vars(previous), 'candidate':candidate, 'Dist':BatchedDist, 'coalesced':coalesced}
    exec(compile(source, __file__+':weighted_chain', 'exec'), namespace)
    namespace[previous.test_three_layers_two_updates_keep_weighted_gradients_and_only_final_flush.__name__](monkeypatch)


def test_recipe_changes_only_paired_transport_binding(monkeypatch):
    monkeypatch.syspath_prepend(str(HERE))
    spec = importlib.util.spec_from_file_location('peer_batch_worker_test', HERE/'small_sft_peer_batch_run.py')
    worker = importlib.util.module_from_spec(spec);spec.loader.exec_module(worker)
    source = (HERE/'small_sft_forward_cache_run.py').read_text()
    changed = worker.rewrite(source)
    assert changed.replace("'../small_sft_peer_batch.py'", "'../small_sft_selective_schedule.py'", 1) == worker.parent.rewrite(source)
    assert candidate.build()._configure_math is candidate.parent.current.configure_math
    compile(changed, 'peer_batch_recipe', 'exec')
