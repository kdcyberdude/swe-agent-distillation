from types import SimpleNamespace
import pytest
from benchmarks.training_perf import large_sft_GPU4_high_stats_binding as candidate


def test_static_constructor_and_page_retirement_code_survive_only_exporter_rebinding():
    assert candidate.static_provider.__code__ is candidate.static.provider.__code__
    assert candidate.static_provider.__globals__=={**candidate.static.provider.__globals__,'high':candidate.high}
    assert candidate.high._provider is candidate.operation._provider
    assert candidate.high.single is candidate.static.high.single
    assert candidate.static_provider.__globals__['frame_class'] is candidate.static.frame_class


def test_other_ranks_never_patch_initial_or_reset_factories_and_GPU6_rejects():
    original=candidate.static.provider;reset=candidate.mixed.global_stage._global.provider
    for rank in (0,1,2,3,5):
        with candidate.binding(rank) as proof:
            assert candidate.static.provider is original and candidate.mixed.global_stage._global.provider is reset
            assert not proof['enabled'] and not proof['created']
        assert proof['restored'] and not proof['failed']
    with pytest.raises(AssertionError):
        with candidate.binding(6):pass


def test_both_constructor_paths_are_restored_after_a_failed_peer(monkeypatch):
    original=candidate.static.provider;reset=candidate.mixed.global_stage._global.provider
    layer=SimpleNamespace(index=47,alias_document=2);core=object();frame=object()
    monkeypatch.setattr(candidate,'provider',lambda *args:(core,frame))
    with pytest.raises(RuntimeError,match='peer'):
        with candidate.binding(4) as proof:
            assert candidate.static.provider is candidate.mixed.global_stage._global.provider
            assert candidate.static.provider(layer,None,32212,None)==(core,frame)
            with pytest.raises(AssertionError):
                with candidate.binding(4):pass
            raise RuntimeError('peer')
    assert candidate.static.provider is original and candidate.mixed.global_stage._global.provider is reset
    assert proof['restored'] and proof['failed'] and not candidate.BOUND
    assert proof['created']==[dict(layer=47,document=2,total=32212,original_static_alias_owner_retained=True,
        single_product_high_stats_and_pending_epilogue=True)]


def test_only_backward_callable_changes_while_alias_storage_forward_and_pending_remain(monkeypatch):
    def backward():pass
    backend=object();backward.__globals__['_joint']=backend
    site=object();layer=SimpleNamespace(index=41,alias_site=site,alias_document=3)
    frame=SimpleNamespace(alias_site=site,alias_document=3,backward_operation=backward,forward_operation=object(),pending=object())
    before=dict(vars(frame));core=object()
    monkeypatch.setattr(candidate,'static_provider',lambda *args:(core,frame))
    torch=SimpleNamespace(cuda=SimpleNamespace(current_device=lambda:4))
    assert candidate.provider(layer,torch,32142,SimpleNamespace(index=4))==(core,frame)
    assert frame.forward_operation is before['forward_operation'] and frame.pending is before['pending']
    assert frame.backward_operation.__globals__['_joint'] is backend
    assert frame.backward_operation.__globals__['_accumulate'] is candidate.operation.pending.accumulate
    with pytest.raises(AssertionError):candidate.provider(layer,torch,32142,SimpleNamespace(index=0))
