from dataclasses import dataclass
from enum import Enum
from types import SimpleNamespace as NS

import pytest

from inference_adk_qat_graph_variants import prepare, select


class Mode(Enum):
    FULL = 1
    PIECEWISE = 2


@dataclass(frozen=True)
class Desc:
    cg_mode: Mode = Mode.FULL
    num_tokens: int = 120
    num_reqs: int = 24
    num_active_loras: int = 0
    num_ubatches: int = 1
    max_query_len: int = 5
    uniform_token_count: int = 5


def fixture():
    desc, other = Desc(), Desc(num_tokens=80, num_reqs=16)
    original, unrelated = object(), object()
    manager = NS(graphs={desc:original,other:unrelated}, _capture_descs={Mode.FULL:[desc,other]},
                 _max_full_descs_to_capture=None, _capture_mem_samples=None)
    return manager, NS(enabled=False), desc, other, original, unrelated


def test_capture_keeps_native_and_unrelated_objects_then_selects_and_restores_exact_variants():
    manager, policy, desc, other, original, unrelated = fixture()
    old_descs, candidate = manager._capture_descs, object()
    def capture():
        assert policy.enabled and desc not in manager.graphs
        assert manager._capture_descs == {Mode.FULL:[desc]}
        assert manager.graphs[other] is unrelated
        manager.graphs[desc] = candidate
    assert prepare(manager, capture, policy)
    assert not policy.enabled and manager._capture_descs is old_descs
    assert manager.graphs[desc] is original and manager.graphs[other] is unrelated
    select(manager, policy, True)
    assert policy.enabled and manager.graphs[desc] is candidate
    select(manager, policy, False)
    assert not policy.enabled and manager.graphs[desc] is original


def test_failed_capture_restores_native_references_descriptor_scope_and_policy():
    manager, policy, desc, other, original, unrelated = fixture()
    old_descs = manager._capture_descs
    def capture(): raise RuntimeError('capture failed')
    with pytest.raises(RuntimeError, match='capture failed'):
        prepare(manager, capture, policy)
    assert manager.graphs == {desc:original,other:unrelated}
    assert manager._capture_descs is old_descs and not policy.enabled


@pytest.mark.parametrize('field,value', [('_max_full_descs_to_capture',3),('_capture_mem_samples',[])])
def test_throwaway_profiling_capture_is_not_modified(field, value):
    manager, policy, *_ = fixture()
    setattr(manager,field,value)
    original = dict(manager.graphs)
    assert not prepare(manager,lambda:pytest.fail('Must not recapture profiling graphs'),policy)
    assert manager.graphs == original and not policy.enabled


@pytest.mark.parametrize('change', [dict(num_tokens=128),dict(num_reqs=32),dict(cg_mode=Mode.PIECEWISE),
    dict(num_active_loras=1),dict(num_ubatches=2),dict(max_query_len=1,uniform_token_count=1)])
def test_undeclared_graph_descriptors_are_preserved(change):
    manager, policy, *_ = fixture()
    manager.graphs = {Desc(**change):object()}
    assert not prepare(manager,lambda:pytest.fail('Must not capture another shape'),policy)
