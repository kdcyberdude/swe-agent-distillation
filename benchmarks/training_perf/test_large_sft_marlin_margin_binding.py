import ctypes
import math
from types import SimpleNamespace

import pytest
import torch

from benchmarks.training_perf import large_sft_marlin_margin_binding as worker


def test_actual_reference_checks_sixteen_real_rows_all_columns_and_partial_last_block(monkeypatch):
    matrix=((torch.arange(21*128).reshape(21,128)%17)-8).bfloat16().requires_grad_()
    weight=((torch.arange(576*128).reshape(576,128)%11)-5).bfloat16()
    calls=[]
    def decode(packed,scales,indices,*,n,k,group_n,offset):
        calls.append((n,k,group_n,offset))
        return weight[offset:offset+n]
    monkeypatch.setattr(worker.decoder,'decode',decode)
    selected,reference=worker.actual_reference(torch,matrix,None,None,None,n=576,k=128)
    assert len(selected)==len(selected.unique())==16 and selected[0]==0 and selected[-1]==20
    assert calls==[(512,128,576,0),(64,128,576,512)]
    assert torch.equal(reference,matrix.detach().double()[selected]@weight.double().T)
    assert reference.shape==(16,576) and not reference.requires_grad


def guarded_group(monkeypatch):
    guard=object.__new__(worker.Binding)
    guard.torch=SimpleNamespace(cuda=SimpleNamespace(current_device=lambda:3,current_stream=lambda card:SimpleNamespace(cuda_stream=71)))
    guard.generation=1
    guard.cache=SimpleNamespace(closed=False,failed=False,stream=71,owner=SimpleNamespace(active=True,generation=1,native=SimpleNamespace()))
    guard.cache.owner.native._native_prepared=guard.cache
    weight=SimpleNamespace(stamp=10);scales=SimpleNamespace(stamp=20);description=dict(group_shape=(16384,5376))
    guard.groups={(id(weight),id(scales)):(description,(10,20))}
    monkeypatch.setattr(worker,'identity',lambda tensor:tensor.stamp)
    return guard,weight,scales,description


def test_actual_prepared_tensor_and_owner_identities_remain_guarded(monkeypatch):
    guard,weight,scales,description=guarded_group(monkeypatch)
    assert guard.group(weight,scales) is description
    scales.stamp+=1
    with pytest.raises(AssertionError,match='Prepared projection storage changed'):guard.group(weight,scales)


@pytest.mark.parametrize('target,field,value',(('cache','closed',True),('cache','failed',True),
    ('owner','active',False),('owner','generation',2),('cache','stream',72),('native','_native_prepared',object())))
def test_retired_or_changed_owner_stream_rejects_before_private_kernel(monkeypatch,target,field,value):
    guard,weight,scales,_=guarded_group(monkeypatch)
    selected={'cache':guard.cache,'owner':guard.cache.owner,'native':guard.cache.owner.native}[target]
    setattr(selected,field,value)
    with pytest.raises(AssertionError):guard.group(weight,scales)


def test_measured_phase_requires_every_geometry_and_forbids_new_checks():
    guard=object.__new__(worker.Binding);guard.warmup=True
    guard.checked={(m,n,k) for m in worker.candidate.ROWS for n,k in worker.candidate.SHAPES}
    guard.stats=dict(complete=True,checked_cases=[dict(passed=True)]*42)
    omitted=guard.checked.pop()
    with pytest.raises(AssertionError):guard.begin_measured_updates()
    assert guard.warmup is True
    guard.checked.add(omitted);guard.begin_measured_updates()
    assert guard.warmup is False


@pytest.mark.parametrize('rank',(0,1,2,4,5))
def test_other_ranks_never_load_or_patch_private_adapter(rank,monkeypatch):
    monkeypatch.setattr(worker.base,'read',lambda *args:pytest.fail('Other GPU entered margin proof or binding'))
    with worker.binding(None,None,None,None,rank=rank,operation=None,output=None) as result:
        assert result==dict(active=False,physical_gpu=rank,calls=0,restored=True,scratch_retired=True)


def test_excluded_gpu_cannot_enter_binding():
    with pytest.raises(AssertionError):
        with worker.binding(None,None,None,None,rank=6,operation=None,output=None):pytest.fail('GPU6 entered binding')


@pytest.mark.parametrize('public_locks',(128,512))
def test_normal_native_workspace_never_reaches_private_adapter(public_locks):
    class Tensor:
        def __init__(self,shape,dtype,device=None):
            self.shape=(shape,) if isinstance(shape,int) else tuple(shape);self.dtype=dtype
            self.device=torch.device('cuda',3);self.is_cuda=True
        def numel(self):return math.prod(self.shape)
        def is_contiguous(self):return True
        def data_ptr(self):return id(self)
        def reshape(self,*shape):
            if -1 in shape:shape=tuple(self.numel()//math.prod(s for s in shape if s!=-1) if s==-1 else s for s in shape)
            return Tensor(shape,self.dtype)
    cuda=SimpleNamespace(current_device=lambda:3,current_stream=lambda card:SimpleNamespace(cuda_stream=71))
    fake=SimpleNamespace(cuda=cuda,empty=Tensor,zeros=Tensor,bfloat16=torch.bfloat16,float32=torch.float32,int32=torch.int32)
    marlin=SimpleNamespace(apply_gptq_marlin_linear=object(),should_use_atomic_add_reduce=lambda *args:False)
    cache=SimpleNamespace(closed=False,failed=False,owner=SimpleNamespace(active=True,generation=1,device=torch.device('cuda',3),native=SimpleNamespace()))
    cache.owner.native._native_prepared=cache
    adapter=object.__new__(worker.candidate.Adapter);calls=[];adapter.error=ctypes.create_string_buffer(64)
    adapter.library=SimpleNamespace(margin_run=lambda *args:calls.append(args) or 0)
    guard=worker.Binding(fake,marlin,None,cache,adapter,'/tmp')
    guard.marlin_scalar=object();guard.checked={(468,16384,5376)}
    guard.group=lambda weight,scale:dict(group_shape=(16384,5376))
    original_workspace=Tensor(public_locks,torch.int32)
    result=guard.apply(Tensor((1,468,5376),torch.bfloat16),Tensor((336,32768),torch.int32),
        Tensor((168,16384),torch.bfloat16),Tensor(0,torch.int32),original_workspace,guard.marlin_scalar,
        16384,5376,input_dtype=torch.bfloat16)
    assert result.shape==(1,468,16384) and guard.stats['calls']==1
    assert len(calls)==1 and calls[0][5]==guard.locks.data_ptr()!=original_workspace.data_ptr()
    assert guard.locks.numel()==512 and guard.stats['workspace_bytes']==2048
