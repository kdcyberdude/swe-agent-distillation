from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from benchmarks.training_perf import large_sft_bounded_transport_capture as worker


def make(tmp_path):
    calls=[]
    class Profile:
        def start(self):calls.append('start')
        def stop(self):calls.append('stop')
        def toggle_collection_dynamic(self,enabled,activities):calls.append(('CPU',enabled,activities))
        def export_chrome_trace(self,path):worker.parent.Path(path).write_text('{}')
    @contextmanager
    def record(label):calls.append(label);yield
    profiler=SimpleNamespace(profile=lambda **kwargs:Profile(),record_function=record,
        ProfilerActivity=SimpleNamespace(CPU='CPU',CUDA='CUDA'))
    def forward(x,spec):calls.append('original');return x
    native=SimpleNamespace(_native_forward=forward)
    capture=worker.Capture(dict(torch=SimpleNamespace(profiler=profiler),native=native,rank=3,output=tmp_path))
    return capture,native,calls,forward


def test_only_CPU_windows_are_toggled_and_native_objects_pass_through(tmp_path):
    capture,native,calls,original=make(tmp_path);x=SimpleNamespace(numel=lambda:1024*5376)
    spec=dict(group_shape=(21504,5376),layer=20,stem='mlp.gate_proj')
    assert native._native_forward(x,spec) is x
    with capture.CPU_window():assert native._native_forward(x,spec) is x
    assert native._native_forward(x,spec) is x
    proof=capture.finish()
    assert native._native_forward is original and proof['native_forward_annotation_calls']==1
    assert proof['total_native_forward_calls']==3 and proof['native_calls_outside_CPU_windows']==2
    assert [row for row in calls if isinstance(row,tuple)]==[('CPU',False,['CPU']),('CPU',True,['CPU']),('CPU',False,['CPU'])]
    assert sum(isinstance(row,str) and row.startswith('SFT_Marlin[') for row in calls)==1
    assert proof['CUDA_continuous_for_entire_capture'] and proof['CPU_annotation_windows']==1


def test_failed_or_nested_window_does_not_leave_CPU_collection_enabled(tmp_path):
    capture,_,_,_=make(tmp_path)
    with pytest.raises(RuntimeError,match='actual failure'):
        with capture.CPU_window():raise RuntimeError('actual failure')
    assert not capture.CPU_enabled
    with capture.CPU_window():
        with pytest.raises(AssertionError):
            with capture.CPU_window():pass
    assert not capture.CPU_enabled
