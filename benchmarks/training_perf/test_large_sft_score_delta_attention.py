from types import SimpleNamespace

import pytest
import torch

from benchmarks.training_perf import large_sft_score_delta_attention as candidate


def test_backward_inverse_preserves_gemms_and_binds_delta_before_its_original_deletion():
    source = candidate.source()
    compile(source,'<score-derived-native-VJP>','exec')
    assert 'delta,ph,pl,dh,dl = _joint(p,dp,statistics,start,length)' in source
    assert 'del dp, delta' in source
    for before,after in reversed(candidate.SEAMS):source = source.replace(after,before)
    assert source == candidate.backward.source()


def test_scoped_compute_preserves_native_factory_empty_fill_global(monkeypatch):
    sentinel = object()
    def original():pass
    monkeypatch.setattr(candidate.backward,'compute',lambda *args:(original,{},sentinel))
    for module in (candidate.fused,candidate.fused.parent,candidate.exporter.parent):
        monkeypatch.setattr(module,'bind',lambda *args:object())
    operation,_,empty_fill = candidate.compute(object(),object())
    assert callable(operation)
    assert operation.__globals__['_empty_fill'] is empty_fill is sentinel


@pytest.mark.parametrize('rank',range(6))
def test_all_natural_document_planes_warm_replay_and_peer_fallback(rank):
    lengths = (32140,32101,32212,32142,32078,32157)
    pair = next(p for p in ((2,0),(3,1),(4,5)) if rank in p)
    sender = rank == pair[0]
    other = pair[1] if sender else pair[0]
    owned = (1,2,3) if sender else (0,1,2,3)
    cursor = SimpleNamespace(window=None)
    state = candidate.ownership.State(torch,cursor,lengths[rank],owned,lengths[other])
    planes = [(start,min(256,lengths[rank]-start)) for start in range(0,lengths[rank],256)
        if candidate.ownership.admitted(start,min(256,lengths[rank]-start))]
    references = {}
    for layer in range(5,60,6):
        cursor.window = 'forward',layer
        for start,length in planes:
            for head in range(4):
                value = torch.full((8*length,2),layer*100000+start+head,dtype=torch.float32)
                state.export(value,start,length)
                if head in owned:references[layer,head,start,length] = value
    for layer in range(59,4,-6):
        cursor.window = 'backward',layer
        for start,length in planes:
            for head in range(4):
                value = torch.full((8*length,2),layer*100000+start+head,dtype=torch.float32)
                state.export(value,start,length)
        with state.compute(lengths[rank],len(owned)):
            for start,length in reversed(planes):
                for head in reversed(owned):
                    assert state.take(start,length) is references.pop((layer,head,start,length))
        if not sender:
            with state.compute(lengths[other],1):
                for start in reversed(range(0,lengths[other],256)):
                    length = min(256,lengths[other]-start)
                    if candidate.ownership.admitted(start,length):assert state.take(start,length) is None
    state.finish()
    assert not references and state.duplicates == state.stored == state.consumed
    assert state.peak_bytes <= 54*2**20
