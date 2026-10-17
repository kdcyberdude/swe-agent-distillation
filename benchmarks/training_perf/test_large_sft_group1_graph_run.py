from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from benchmarks.training_perf import large_sft_group1_graph_run as worker


@pytest.mark.parametrize('failed',[False,True])
def test_graph_pools_release_before_head_restore_including_failure(monkeypatch,failed):
    events = []
    torch = SimpleNamespace(cuda=SimpleNamespace(
        synchronize=lambda:events.append('synchronize'),
        empty_cache=lambda:events.append('empty_cache')))
    def replay():
        return SimpleNamespace(graph=SimpleNamespace(reset=lambda:events.append('reset')),
            inputs=object(),outputs=object(),geometry=object(),stats={'captures':1})
    backward,forward = replay(),replay()
    core = SimpleNamespace(graph_stats=backward.stats,forward_graph_stats={'global':forward.stats})
    forwards = {None:(forward,object())}
    registry = [(torch,core,backward,forwards)]
    @contextmanager
    def head(*args,**kwargs):
        try:yield {'stats':{}}
        finally:events.append('head_restore')
    monkeypatch.setattr(worker.storage,'head_binding',head)
    def run():
        with worker.head_binding(registry)(None,torch,None,rank=2) as context:
            if failed:raise RuntimeError('original failure')
        return context
    if failed:
        with pytest.raises(RuntimeError,match='original failure'):run()
    else:
        assert run()['stats']['attention_CUDA_graphs']['released_before_head_restore']
    assert events == ['synchronize','reset','synchronize','reset','empty_cache','head_restore']
    assert not registry and not forwards
    for row in (backward,forward):
        assert row.inputs is row.outputs is row.graph is row.geometry is None
        assert row.stats['released']


def test_private_worker_composes_original_source_inverse_without_mutating_parent(monkeypatch):
    monkeypatch.setenv('LOCAL_RANK','2')
    original = worker.parent.group2.make_run
    run = worker.make_run(dict(norm_native_reductions=False,
        saved_decoders_per_group={str(i):1 for i in range(6)}),SimpleNamespace(),object())
    assert run.sft600_source_inverse_verified
    assert worker.parent.group2.make_run is original
    assert '_graph_head_binding' not in original.__code__.co_names
