from contextlib import contextmanager,nullcontext
from types import SimpleNamespace

import pytest

from benchmarks.training_perf import large_sft_ans_backward_trace_probe as worker


def test_only_one_selected_warm_packet_is_profiled_without_changing_return(tmp_path):
    calls=[]
    class Profile:
        def __enter__(self):calls.append('profile');return self
        def __exit__(self,*args):pass
        def export_chrome_trace(self,path):open(path,'w').write('{}')
    profiler=SimpleNamespace(profile=lambda **kw:Profile(),ProfilerActivity=SimpleNamespace(CPU=1,CUDA=2),
        record_function=lambda name:nullcontext())
    torch=SimpleNamespace(profiler=profiler)
    execution=SimpleNamespace(repetition=0);memory=SimpleNamespace(ACTIVE=SimpleNamespace(execution=execution))
    values=SimpleNamespace(document=2);stage=SimpleNamespace(layers=[SimpleNamespace(values=values)])
    def original(stage,start,*,token):calls.append((start,token));return token
    capture=worker.Capture(tmp_path/'trace.json')
    assert capture.run(torch,memory,original,stage,16384,token='cold')=='cold'
    execution.repetition=1;values.document=1
    assert capture.run(torch,memory,original,stage,16384,token='other_doc')=='other_doc'
    values.document=2
    assert capture.run(torch,memory,original,stage,0,token='other_packet')=='other_packet'
    assert capture.run(torch,memory,original,stage,16384,token='selected')=='selected'
    assert calls.count('profile')==1 and capture.proof['excluded_from_timing']
    with pytest.raises(AssertionError):capture.run(torch,memory,original,stage,16384,token='duplicate')


@pytest.mark.parametrize('raises',[False,True])
def test_stage_method_restores_before_parent_profile_on_success_and_failure(monkeypatch,raises):
    class Stage:
        def backward(self,*args):return args
    original=Stage.backward;order=[]
    @contextmanager
    def parent(*args):
        try:yield []
        finally:
            assert Stage.backward is original;order.append('parent_restored')
    monkeypatch.setattr(worker,'base_profile',parent)
    monkeypatch.setattr(worker,'TRACE',SimpleNamespace(run=lambda torch,memory,fn,stage,*args,**kw:fn(stage,*args,**kw)))
    try:
        with worker.packet_profile(None,Stage,None):
            assert Stage().backward(7)==(7,)
            if raises:raise RuntimeError('stage failure')
    except RuntimeError:assert raises
    assert Stage.backward is original and order==['parent_restored']
