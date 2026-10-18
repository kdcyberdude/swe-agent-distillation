from copy import copy
from types import SimpleNamespace
import pytest
from benchmarks.training_perf import large_sft_root_anchor_cache_v3 as m
from benchmarks.training_perf.large_sft_document_stage import Layer


def test_shallow_stage_copy_finishes_active_layer_owner_even_when_first_context_has_new_forward():
    first=SimpleNamespace(report=lambda:(_ for _ in ()).throw(AssertionError('First context has a new live document')))
    second=SimpleNamespace(report=lambda:dict(all_owners_closed=True,document=1))
    contexts=[SimpleNamespace(values=SimpleNamespace(root_plan=p)) for p in (first,second)]
    original=SimpleNamespace(root_anchors=first,layers=[contexts[0]])
    execution=copy(original);active=[1];execution.layers=[Layer(contexts,active)]
    report=m.finish(execution,lambda stage:dict(original_layer_finish_completed=True))
    assert report['root_anchor_cache']==dict(all_owners_closed=True,document=1)
    assert execution.root_anchors is first
    execution.layers.append(SimpleNamespace(values=SimpleNamespace(root_plan=first)))
    with pytest.raises(AssertionError,match='Mixed document'):m.finish(execution,lambda stage:{})


def test_active_finish_binding_restores_all_nested_stage_methods():
    stage=m.parent.parent.mixed.Stage;old=stage.finish;owned='finish' in vars(stage)
    with m.binding() as proof:assert stage.finish is not old
    assert proof['restored'] and stage.finish is old and ('finish' in vars(stage))==owned
