from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from benchmarks.training_perf import large_sft_prepared_transport_capture as worker
from benchmarks.training_perf import large_sft_prepared_capture_probe as probe


def make(tmp_path):
    calls=[]
    class Profile:
        def start(self):pass
        def stop(self):pass
        def toggle_collection_dynamic(self,enabled,activities):calls.append(('CPU',enabled))
        def export_chrome_trace(self,path):worker.parent.parent.Path(path).write_text('{}')
    @contextmanager
    def record(label):calls.append(label);yield
    profiler=SimpleNamespace(profile=lambda **kwargs:Profile(),record_function=record,
        ProfilerActivity=SimpleNamespace(CPU='CPU',CUDA='CUDA'))
    sentinel=object();weight=object();scale=object()
    def apply(*args,**kwargs):calls.append((args,kwargs));return sentinel
    marlin=SimpleNamespace(apply_gptq_marlin_linear=apply)
    def forward(x,spec):return marlin.apply_gptq_marlin_linear(x,weight,scale,'unchanged',
        output_size_per_partition=43008,input_size_per_partition=5376,use_fp32_reduce=True)
    native=SimpleNamespace(_native_forward=forward)
    group=dict(layer=20,stem='mlp.gate_proj',group_shape=(43008,5376))
    scope=dict(torch=SimpleNamespace(profiler=profiler),native=native,rank=3,output=tmp_path,
        marlin=marlin,prepared_projection_groups={(id(weight),id(scale)):group})
    return scope,calls,sentinel,forward,apply


def test_saved_grouped_forward_reaches_actual_apply_and_preserves_arguments(tmp_path):
    scope,calls,value,saved,apply=make(tmp_path);capture=worker.Capture(scope)
    x=SimpleNamespace(shape=(1,1024,5376),numel=lambda:1024*5376)
    assert scope['native']._native_forward is saved
    assert saved(x,{}) is value
    with capture.CPU_window():assert saved(x,{}) is value
    assert saved(x,{}) is value
    proof=capture.finish()
    assert proof['native_forward_annotation_calls']==1 and proof['total_native_forward_calls']==3
    assert proof['actual_apply_hook_restored'] and scope['marlin'].apply_gptq_marlin_linear is apply
    labels=[row for row in calls if isinstance(row,str)]
    assert labels==['SFT_Marlin[L=20,M=1024,N=43008,K=5376,stem=mlp.gate_proj]']
    forwarded=[row for row in calls if isinstance(row,tuple) and isinstance(row[0],tuple)]
    assert len(forwarded)==3 and all(row[0][0] is x and row[0][-1]=='unchanged' for row in forwarded)
    assert all(row[1]==dict(output_size_per_partition=43008,input_size_per_partition=5376,use_fp32_reduce=True) for row in forwarded)


def test_unknown_prepared_identity_fails_and_window_closes(tmp_path):
    scope,_,_,_,_=make(tmp_path);capture=worker.Capture(scope)
    with pytest.raises(KeyError):
        with capture.CPU_window():scope['marlin'].apply_gptq_marlin_linear(object(),object(),object())
    assert not capture.CPU_enabled
    capture.restore()


def test_foreign_apply_hook_is_never_overwritten(tmp_path):
    scope,_,_,_,_=make(tmp_path);capture=worker.Capture(scope)
    foreign=object();scope['marlin'].apply_gptq_marlin_linear=foreign
    with pytest.raises(AssertionError):capture.restore()
    assert scope['marlin'].apply_gptq_marlin_linear is foreign


def test_prepared_group_inventory_is_read_only_and_selects_first_slice():
    weight=object();scale=object();key=('checkpoint',('gate','up'),(43008,5376))
    first=dict(path=key[0],group_stems=key[1],group_shape=key[2],output_slice=(0,21504),layer=20,stem='gate')
    second={**first,'output_slice':(21504,43008),'stem':'up'}
    policy=SimpleNamespace(modules=lambda:[SimpleNamespace(_actor_native_marlin_spec=x) for x in (first,second)])
    values={key:((weight,scale),('unchanged stamps',))};cache=SimpleNamespace(values=values)
    groups=worker.prepared_groups(policy,cache)
    assert groups=={(id(weight),id(scale)):dict(layer=20,stem='gate',group_shape=(43008,5376))}
    assert cache.values is values


def test_probe_bypasses_top_hook_but_retains_all_cuda_correlation_and_byte_gates():
    source=probe.source()
    assert 'saved_forward=native._native_forward' in source and 'actual=saved_forward(x,spec)' in source
    assert "proof['actual_apply_hook_restored']" in source
    assert "parsed['CUDA_Marlin_kernels']==14" in source and "parsed['matched_CUDA_Marlin_kernels']==8" in source
    assert 'actual.view(torch.int16),reference.view(torch.int16)' in source
