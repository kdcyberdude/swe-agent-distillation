import ctypes
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from benchmarks.training_perf import large_sft_marlin_margin_shapes as worker
from benchmarks.training_perf import large_sft_marlin_margin_shapes_probe as probe


def test_cpp_dispatcher_and_abi_are_unchanged_outside_exact_geometry_guard():
    directory=Path(worker.__file__).parent
    original=(directory/'large_sft_marlin_margin.cpp').read_text()
    changed=(directory/'large_sft_marlin_margin_shapes.cpp').read_text()
    before='m != 1024 || n % 64 || k % 64 || device != 3 ||'
    after='(m != 334 && m != 357 && m != 396 && m != 398 && m != 413 && m != 468 && m != 1024) ||\n        !((n == 16384 && k == 5376) || (n == 20480 && k == 5376) ||\n          (n == 5376 && k == 8192) || (n == 5376 && k == 16384) ||\n          (n == 43008 && k == 5376) || (n == 5376 && k == 21504)) || device != 3 ||'
    assert original.count(before)==changed.count(after)==1 and changed.replace(after,before,1)==original
    assert worker.ROWS==tuple(sorted({length-31*1024 for length in (32140,32101,32212,32142,32078,32157)}|{1024}))


def operands(m,n,k):
    def tensor(shape,dtype):return SimpleNamespace(shape=shape,dtype=dtype,device=torch.device('cuda',3),is_cuda=True,
        is_contiguous=lambda:True,data_ptr=lambda:100,numel=lambda:worker.SCRATCH)
    return dict(a=tensor((m,k),torch.bfloat16),b=tensor((k//16,n*2),torch.int32),
        scales=tensor((k//32,n),torch.bfloat16),locks=tensor((512,),torch.int32),
        c=tensor((m,n),torch.bfloat16),temporary=tensor((worker.SCRATCH,),torch.float32),sms=124)


@pytest.mark.parametrize('m',worker.ROWS)
@pytest.mark.parametrize('n,k',worker.SHAPES)
def test_all42_geometries_pass_only_the_pinned_dispatch_arguments(m,n,k,monkeypatch):
    adapter=object.__new__(worker.Adapter);calls=[]
    adapter.library=SimpleNamespace(margin_run=lambda *args:calls.append(args) or 0);adapter.error=ctypes.create_string_buffer(64)
    monkeypatch.setattr(torch.cuda,'current_device',lambda:3)
    monkeypatch.setattr(torch.cuda,'current_stream',lambda device:SimpleNamespace(cuda_stream=71))
    values=operands(m,n,k)
    assert adapter.run(torch,**values) is values['c']
    assert calls==[(100,100,100,100,100,100,m,n,k,3,71,124,adapter.error,64)]


@pytest.mark.parametrize('field,value',(('sms',120),('a','device'),('scales','dtype'),('b','shape')))
def test_changed_storage_or_device_rejects_before_dispatch(field,value,monkeypatch):
    adapter=object.__new__(worker.Adapter)
    adapter.library=SimpleNamespace(margin_run=lambda *args:pytest.fail('Invalid ABI reached dispatcher'))
    values=operands(468,16384,5376)
    if field=='sms':values[field]=value
    elif value=='device':values[field].device=torch.device('cuda',6)
    elif value=='dtype':values[field].dtype=torch.float16
    else:values[field].shape=(1,1)
    with pytest.raises(AssertionError):adapter.run(torch,**values)


@pytest.mark.parametrize('field,value',(('physical_gpu',0),('rows',[1024]),('SM_counts',[128,120]),
    ('GPU_cap_bytes',7*2**30),('worker_seconds',181),('updates',1),('policy',{}),('CUDA_DEVICE_MAX_CONNECTIONS',32)))
def test_unadmitted_resource_or_math_plan_rejects_before_checkpoint_access(field,value):
    plan=dict(physical_gpu=3,rows=list(worker.ROWS),shapes=[list(s) for s in worker.SHAPES],policy=probe.POLICY,
        SM_counts=[128,124],worker_seconds=180,GPU_cap_bytes=6*2**30,host_bound_GiB=8,updates=0,
        CUDA_DEVICE_MAX_CONNECTIONS=8,CUDA_DEVICE_MAX_COPY_CONNECTIONS=8,pairs=12,sleep_cycles=60_000_000)
    with pytest.raises(AssertionError):probe.validate_plan({**plan,field:value})
