from types import SimpleNamespace
from benchmarks.training_perf import large_sft_fresh_decode_expand_model as model
from benchmarks.training_perf import large_sft_fresh_decode_expand_readout as reader


def test_only_declared_cards_retain_the_exact_same_guarded_frozen_weights(monkeypatch):
    calls=[]
    monkeypatch.setattr(model.parent,'Cache',lambda *args,**kwargs:calls.append(('retained',args[-1],kwargs)) or 'retained')
    monkeypatch.setattr(model.parent,'NativeCache',lambda *args:calls.append(('native',args[-1])) or 'native')
    assert [model.cache_factory(None,None,1,rank) for rank in range(6)]==['retained','native','retained','native','retained','native']
    for kind,rank,*rest in calls:
        if kind=='retained':
            assert rest[0]==dict(selected_stems=model.SELECTED_BY_RANK[rank],resident_cap_bytes=model.RESIDENT_BY_RANK[rank])
    assert model.SELECTED_BY_RANK[2] is model.parent.SELECTED
    assert {rank:len(stems) for rank,stems in model.SELECTED_BY_RANK.items()}=={0:4,2:10,4:8}
    events=[]
    for rank in range(6):model.release(SimpleNamespace(stats={'rank':rank},release_resident_after_join=lambda rank=rank:events.append(rank)))
    assert events==[0,2,4]


def test_all_ranks_use_existing_lookahead_implementations_and_unchanged_update_code(monkeypatch):
    monkeypatch.setattr(model.parent,'lookahead_binding',lambda *,rank:('existing_GPU2',rank))
    monkeypatch.setattr(model.parent.lookahead,'binding',lambda *,rank:('original_other_cards',rank))
    for rank in range(6):assert model.lookahead_binding(rank=rank)==('existing_GPU2' if rank==2 else 'original_other_cards',rank)
    assert model.worker.__code__ is model.parent.worker.__code__
    assert model.make_execution.__code__ is model.parent.make_execution.__code__
    assert model.native_binding.__wrapped__.__code__ is model.parent.native_binding.__wrapped__.__code__
    assert model.native_binding.__wrapped__.__globals__['Cache'] is model.cache_factory
    assert model.native_binding.__wrapped__.__globals__['_release'] is model.release


def test_original_reader_gates_survive_all_extra_domain_checks():
    source=reader.source()
    for before,after in reversed(reader.SEAMS):source=source.replace(after,before,1)
    assert source==reader.inspect.getsource(reader.parent.closed)
    assert reader.validate_results.__code__ is reader.parent.validate_results.__code__
    assert reader.validate_results.__globals__['model'].validate_plan is reader.closed_validate
    assert reader.read_completion.__globals__['read_async'] is reader.read_async
