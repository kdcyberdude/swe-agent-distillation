from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch

from benchmarks.training_perf import large_sft_KV_lookahead_stage as candidate


@pytest.mark.parametrize('fail',[False,True])
def test_native_dispatch_shares_one_policy_scope_and_restores_every_layer(monkeypatch,fail):
    scopes=[];calls=[]
    @contextmanager
    def shared(*_args):
        scopes.append('enter')
        try:yield
        finally:scopes.append('exit')
    monkeypatch.setattr(candidate.parent.stage,'binding',shared)
    execution=object.__new__(candidate.Stage);execution.torch=torch;execution.policy=object()
    def native(inputs,spec):calls.append(spec['layer']);return inputs+spec['layer']
    execution.native=SimpleNamespace(_native_forward=native);execution.layers=[]
    for index in (0,2):
        layer=object.__new__(candidate.lookahead.Layer)
        layer.index=index;layer.torch=torch;layer.mode='forward';layer.preparing=True
        layer.prepared_base={};layer.current_base=None;layer.native=execution.native
        layer.base_captures=layer.base_hits=layer.base_checks=layer.fresh_base_outputs=0
        layer.verify_native_base=False;execution.layers.append(layer)
    def execute():
        with execution.binding():
            for layer in execution.layers:
                spec=dict(layer=layer.index,stem='q_proj')
                inputs=torch.ones((1,2,3),dtype=torch.bfloat16)
                execution.native._native_forward(inputs,spec)
                layer.current_base=dict(start=1024,values=layer.prepared_base)
                layer.preparing=False;layer.mode='replay';layer.start=1024
                assert torch.equal(execution.native._native_forward(inputs,spec),inputs+layer.index)
            assert scopes==['enter'] and calls==[0,2]
            if fail:raise RuntimeError('retained stage exception')
    if fail:
        with pytest.raises(RuntimeError,match='retained stage exception'):execute()
    else:execute()
    assert scopes==['enter','exit'] and execution.native._native_forward is native
    assert all(layer.base_captures==layer.base_hits==1 for layer in execution.layers)


def test_document_reset_retains_ring_storage_and_clears_lookahead_state():
    execution=object.__new__(candidate.Stage);execution.torch=torch
    totals=[]
    layer=SimpleNamespace(index=0,current_base=None,preparing=False,saved_fields={},fields=None,
        frame=SimpleNamespace(forward_operation=object()),
        values=SimpleNamespace(closed=True,device=torch.device('cpu'),begin=totals.append),
        lookahead_prepares=31,base_captures=93,base_hits=93,base_checks=93,fresh_base_outputs=3,
        stub_O=31,extra_root_bytes=100,extra_events=[object()])
    execution.layers=[layer]
    positions={False:(torch.empty(1),torch.empty(1))}
    execution.reset(32101,positions)
    assert totals==[32101] and layer.total==32101 and layer.positions is positions[False]
    assert layer.frame.k.shape==layer.frame.v.shape==(1,16,2048,256)
    assert layer.frame.forward_cursor.total==32101 and layer.frame.tags.total==32101
    assert layer.lookahead_prepares==layer.base_captures==layer.base_hits==layer.base_checks==0
    assert layer.extra_events==[] and layer.extra_root_bytes==0 and layer.prepared_base is None


def test_timed_probe_finishes_its_actual_stage_and_excludes_debug_iteration(monkeypatch):
    from benchmarks.training_perf import large_sft_KV_lookahead_stage_probe as probe
    monkeypatch.setattr(candidate.Stage,'finish',lambda self:dict(actual_stage_finished=True))
    execution=object.__new__(probe.TimedStage)
    execution.torch=SimpleNamespace(cuda=SimpleNamespace(synchronize=lambda:None));execution.iteration=1
    def event(milliseconds):return SimpleNamespace(elapsed_time=lambda _other:milliseconds)
    execution.events=[(0,'backward',event(1000),object()),(1,'forward',event(20),object()),
        (1,'backward',event(40),object())]
    report=execution.finish()
    assert report['actual_stage_finished']
    assert report['timings']==dict(forward=dict(calls=1,CUDA_seconds=.02),backward=dict(calls=1,CUDA_seconds=.04))
    compile(probe.source(),'actual native-control reuse source','exec')
