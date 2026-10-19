"""Binding checks; reuse qualified own-first arithmetic and byte-transport proofs."""
import inspect
from types import SimpleNamespace

import pytest

import small_sft_head_pair_direct as candidate
import small_sft_head_pair_direct_probe as probe


@pytest.mark.parametrize('rank', [0, 2])
def test_binding_retains_original_arithmetic_and_accounts_raw_ipc(monkeypatch, rank):
    observed = {}
    class Wire:
        def __init__(self, *args, **kwargs):observed.update(args=args, kwargs=kwargs)
        def send(self, value):return ('send', value)
        def receive(self, value):return ('receive', value)
        def close(self):observed['closed'] = True
        def receipt(self):return dict(progress_workers_closed=observed.get('closed', False))
    monkeypatch.setattr(candidate, 'Wire', Wire)
    monkeypatch.setattr(candidate, 'Runtime', lambda path:('runtime', path))
    torch, group, data, close, own, partial = [object() for _ in range(6)]
    dist = SimpleNamespace(get_backend=lambda:'nccl')
    pair = candidate.HeadPair(torch, dist, group, rank, own, partial,
                              host_group=data, close_group=close, cudart='libcudart')
    assert observed['args'] == (torch, dist, data, close)
    assert observed['kwargs'] == dict(device=rank, peer=2 if rank == 0 else 0,
                                     capacity=128*2**20, runtime=('runtime', 'libcudart'))
    assert pair.own is own and pair.partial is partial and pair.context is None and not pair.active
    assert candidate.HeadPair.forward is candidate.OwnFirst.forward
    assert candidate.HeadPair.backward is candidate.OwnFirst.backward
    assert pair.send(9) == ('send', 9) and pair.receive(8) == ('receive', 8)
    pair.close()
    assert pair.receipt() == dict(progress_workers_closed=True, default_NCCL_world_preserved=True,
                                  active=False, receiver_context_live=False)
    source = probe.rewrite(inspect.getsource(probe.host.parent.main))
    compile(source, 'direct-peer-private-probe', 'exec')
    assert source.count('range(21)') == 2 and 'pair.wire.buffers.allocated_peak<=12*2**30' in source
    assert 'try:pair.close()' in source and "report['direct_peer_copy']=pair.receipt()" in source
