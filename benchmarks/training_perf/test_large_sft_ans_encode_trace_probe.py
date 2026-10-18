from contextlib import nullcontext
import json
from types import SimpleNamespace

import pytest

from benchmarks.training_perf import large_sft_ans_encode_trace_probe as worker


@pytest.mark.parametrize('card,captures',[(3,1),(0,0)])
def test_trace_captures_only_middle_record_on_selected_4090(tmp_path,monkeypatch,card,captures):
    calls=[];observed=[];ranges=[]
    class Capture:
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def export_chrome_trace(self,path):
            from pathlib import Path
            Path(path).write_text(json.dumps(dict(traceEvents=[])))
    def capture(**kwargs):
        assert kwargs==dict(activities=['CPU','CUDA'],record_shapes=False,profile_memory=False,with_stack=False)
        calls.append(kwargs);return Capture()
    torch=SimpleNamespace(profiler=SimpleNamespace(profile=capture,ProfilerActivity=SimpleNamespace(CPU='CPU',CUDA='CUDA'),
        record_function=lambda name:(ranges.append(name),nullcontext())[1]))
    def encode(self,torch,value):
        for _ in range(6):_clock()
        self.encoded+=1;observed.append(value);return value
    monkeypatch.setitem(encode.__globals__,'_clock',lambda:0.)
    monkeypatch.setattr(worker.profile.Backend,'encode',encode)
    backend=worker.Backend(dict(ANS_API_trace_output=str(tmp_path)));backend.device=card
    values=[object() for _ in range(4)]
    for value in values:assert backend.encode(torch,value) is value
    assert len(calls)==captures and observed==values and backend.encoded==4
    assert (backend.API_trace is not None)==bool(captures)
    assert ranges==(['ANS_middle_record_encode',*('ANS_'+phase for phase in worker.PHASES)] if captures else [])


def test_trace_operation_keeps_original_record_and_owner_controls():
    assert worker.operation.__code__ is worker.parent.run.__code__
    assert worker.operation.__globals__['fields'].Backend is worker.Backend
    assert worker.operation.__globals__['_full_fields']==(('gate',21504),('up',21504),('down',5376))


def test_phase_ranges_close_when_the_observed_operation_fails():
    events=[]
    class Range:
        def __init__(self,name):self.name=name
        def __enter__(self):events.append(('enter',self.name))
        def __exit__(self,*args):events.append(('exit',self.name))
    torch=SimpleNamespace(profiler=SimpleNamespace(record_function=Range))
    clock=worker.PhaseClock(torch)
    with pytest.raises(RuntimeError,match='encode failure'):
        try:
            clock();clock();raise RuntimeError('encode failure')
        finally:clock.close()
    assert events==[('enter','ANS_initialize_pack_config'),('exit','ANS_initialize_pack_config'),
        ('enter','ANS_encode_submit'),('exit','ANS_encode_submit')]
    assert clock.active is None
