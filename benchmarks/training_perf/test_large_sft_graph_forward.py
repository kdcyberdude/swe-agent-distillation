from types import ModuleType,SimpleNamespace

import pytest
import torch

from benchmarks.training_perf import large_sft_graph_forward as candidate
from benchmarks.training_perf import large_sft_run as base


class CPU:
    def __getattr__(self,name):return getattr(torch,name)
    backends = SimpleNamespace(cuda=SimpleNamespace(matmul=SimpleNamespace(
        allow_tf32=False,allow_bf16_reduced_precision_reduction=False,
        allow_fp16_reduced_precision_reduction=False)))
    def mm(self,left,right,*,out_dtype):
        assert out_dtype == torch.float32 and left.dtype == right.dtype == torch.bfloat16
        return torch.mm(left.float(),right.float())


@pytest.mark.parametrize('window,dim,kv,length',[(None,512,4,13),(1024,256,16,13),
    (None,8,4,513),(1024,8,16,1037)])
def test_one_kv_native_forward_source_inverse_and_output_lifetime(window,dim,kv,length):
    native = candidate.native
    source,_,_ = base.load(native.NATIVE,'one_kv_CPU_source').sources()
    source = native.transform(source)
    changed = candidate.one_kv_source(source)
    inverse = changed
    for before,after,count in reversed(candidate.SEAMS):inverse = inverse.replace(after,before,count)
    assert inverse == source
    def load(text):
        module = ModuleType('one_kv_forward_CPU')
        text = text.replace('x.device.type != "cuda"','x.device.type != "cpu"')
        if dim == 8:
            text = text.replace('dim == 256','dim in (8,256)').replace('dim == 512','dim in (8,512)')
            before = 'q.shape[2] not in '+repr((1,13,129,*native.LENGTHS))
            assert text.count(before) == 1
            text = text.replace(before,'q.shape[2] not in (513,1037)',1)
        module.__dict__['_probability_pack'] = lambda t,a:(a.bfloat16(),(a-a.bfloat16().float()).bfloat16())
        exec(compile(text,'<one_kv_forward_CPU>','exec'),module.__dict__)
        return module.create(CPU(),enabled=True)
    native_core,single = load(source),load(changed)
    torch.manual_seed(777)
    q,k,v = (torch.randn(1,heads,length,dim).mul(.2).bfloat16() for heads in (32,kv,kv))
    expected = native_core.forward(q,k,v,window)
    scratch = None
    def operation(a,b,c):
        nonlocal scratch
        result = single.forward(a,b,c,window)
        if scratch is None:scratch = torch.empty_like(result)
        scratch.copy_(result)
        return scratch
    actual = candidate.partitioned_forward(torch,operation,q,k,v)
    zeros = candidate.partitioned_forward(torch,operation,q,k,torch.zeros_like(v))
    assert torch.equal(actual,expected) and not zeros.count_nonzero()
    with pytest.raises(ValueError):single.forward(q,k,v,window)
