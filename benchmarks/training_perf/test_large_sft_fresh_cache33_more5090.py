from types import SimpleNamespace
import pytest
from benchmarks.training_perf import large_sft_fresh_cache33_more5090_model as model,large_sft_fresh_cache33_more5090_readout as reader


def test_residency_stays_on_declared_cards_and_releases_only_after_original_join(monkeypatch):
    calls=[]
    monkeypatch.setattr(model.reuse,'Cache',lambda *args,**kwargs:calls.append((args[-1],kwargs)) or 'retained')
    monkeypatch.setattr(model.reuse,'NativeCache',lambda *args:'native')
    assert [model.cache_factory(None,None,1,rank) for rank in range(6)]==['native','retained','retained','native','native','retained']
    for rank,kwargs in calls:assert kwargs==dict(selected_stems=model.SELECTED_BY_RANK[rank],resident_cap_bytes=2312110080)
    assert model.SELECTED_BY_RANK[2] is model.parent.SELECTED
    events=[]
    for rank in range(6):model.release(SimpleNamespace(stats={'rank':rank},release_resident_after_join=lambda rank=rank:events.append(rank)))
    assert events==[1,2,5]
    assert model.native_binding.__wrapped__.__code__ is model.reuse.native_binding.__wrapped__.__code__


def test_memory_bound_rejects_overflow_changed_caps_and_unqualified_claims():
    cards=[dict(rank=rank,added_resident_bytes=2312110080,scratch_allowance_bytes=256*2**20,original_margin_bytes=32*2**20,
        original_cap_bytes=28*2**30,baseline_peak_allocated_bytes=24*2**30,external_KV_bytes=2**29,
        conditional_live_bytes=24*2**30+2**29+2312110080+256*2**20) for rank in (1,5)]
    proof=dict(actual_model_memory_qualified=False,reservation_and_fragmentation_qualified=False,
        selected_stems_by_rank={str(rank):list(selected) for rank,selected in model.SELECTED_BY_RANK.items()},cards=cards)
    plan=dict(effective_allocator_caps_bytes={'1':28*2**30,'5':28*2**30});model.validate_memory(proof,plan)
    for changes in ({'baseline_peak_allocated_bytes':27*2**30},{'original_cap_bytes':30*2**30}):
        with pytest.raises(AssertionError):model.validate_memory({**proof,'cards':[{**cards[0],**changes},cards[1]]},plan)
    with pytest.raises(AssertionError):model.validate_memory({**proof,'actual_model_memory_qualified':True},plan)


def test_original_math_lookahead_cache_placement_and_exact_reader_gates_survive():
    assert model.worker.__code__ is model.parent.worker.__code__
    assert model.worker.__globals__['_make_execution'] is model.parent.worker.__globals__['_make_execution']
    assert model.worker.__globals__['schedule'] is model.parent.worker.__globals__['schedule']
    source=reader.source()
    for before,after in reversed(reader.SEAMS):source=source.replace(after,before,1)
    assert source==reader.inspect.getsource(reader.parent.parent.closed)
    assert reader.read_storage.__code__ is reader.parent.closed.__code__
    assert reader.validate_results.__code__ is reader.parent.validate_results.__code__
    assert reader.read_completion.__globals__['read_async'] is reader.read_async
