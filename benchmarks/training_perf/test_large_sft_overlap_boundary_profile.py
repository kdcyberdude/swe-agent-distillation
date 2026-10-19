from types import SimpleNamespace

import pytest

from benchmarks.training_perf import large_sft_overlap_boundary_profile as m


def test_events_follow_recycled_document_and_delegate_original_arguments_and_results():
    calls=[];timings=[];result=object()
    def forward(*args):calls.append(('F',args));return result
    def backward(*args):calls.append(('B',args));return result
    layers=[SimpleNamespace(index=index,values=SimpleNamespace(document=document),forward=forward,backward=backward)
        for document,index in ((0,20),(1,20),(2,20),(0,21))]
    def timed(*args):timings.append(args[:4]);return args[4](*args[5:])
    execution=SimpleNamespace(stage=2,states=[SimpleNamespace(layers=[layer]) for layer in layers[:3]],timed=timed)
    execution.states[0].layers.append(layers[3]);m.instrument(execution)
    value=SimpleNamespace(shape=(1,77,5376));parameters=object()
    assert layers[0].forward(value,1024) is result
    layers[0].values.document=3
    assert layers[0].backward(2048,value,parameters) is result
    assert timings==[('boundary20_forward',0,1024,1101),('boundary20_backward',3,2048,2125)]
    assert calls==[('F',(value,1024)),('B',(2048,value,parameters))]
    assert layers[3].forward is forward and layers[3].backward is backward
    assert m._worker.__globals__['_make_execution'] is m.make_execution
    assert m.main.__globals__['cleanup_ranks'].__globals__['__file__']==m.__file__


def test_observer_propagates_the_original_failure():
    def fail(*args):raise RuntimeError('original operation failed')
    layer=SimpleNamespace(index=20,values=SimpleNamespace(document=0),forward=fail,backward=fail)
    execution=SimpleNamespace(stage=2,states=[SimpleNamespace(layers=[layer])],timed=lambda *args:args[4](*args[5:]))
    m.instrument(execution)
    with pytest.raises(RuntimeError,match='original operation failed'):
        layer.forward(SimpleNamespace(shape=(1,2,5376)),0)


@pytest.mark.parametrize('rank,repetition,enabled',[(3,1,True),(3,2,False),(0,1,False)])
def test_trace_is_limited_to_gpu3_first_measured_update_and_keeps_return_value(tmp_path,rank,repetition,enabled):
    calls=[];result=object()
    class Capture:
        def __enter__(self):calls.append('enter');return self
        def __exit__(self,*args):calls.append('close')
        def export_chrome_trace(self,path):
            from pathlib import Path
            calls.append('export');Path(path).write_text('{"traceEvents":[]}')
    def profile(**options):
        assert options==dict(activities=['CPU','CUDA'],record_shapes=False,profile_memory=False,with_stack=False)
        calls.append('profile');return Capture()
    execution=SimpleNamespace(torch=SimpleNamespace(profiler=SimpleNamespace(profile=profile,
        ProfilerActivity=SimpleNamespace(CPU='CPU',CUDA='CUDA'))))
    scope=dict(rank=rank,repetition=repetition,output=tmp_path,report={})
    def execute(value):assert value is scope;calls.append('execute');return result
    assert m.traced(execution,execute,scope) is result
    assert calls==(['profile','enter','execute','close','export'] if enabled else ['execute'])
    if enabled:
        witness=scope['report']['critical_trace'];assert witness['sha256']==m.base.sha(witness['path'])
        assert witness['trace_and_export_inside_step_clock'] and not witness['performance_promotion_allowed']
    else:assert not scope['report']
