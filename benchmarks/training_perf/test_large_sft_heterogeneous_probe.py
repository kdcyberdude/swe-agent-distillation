import pytest
import torch

from benchmarks.training_perf import large_sft_heterogeneous_probe as candidate
from test_large_sft_joined_attention import CPU,cpu_module


@pytest.mark.parametrize('sparse',[False,True])
def test_three_plus_one_partition_preserves_all_kv_and_caller_gradients(sparse):
    torch.manual_seed(17)
    q,k,v = (torch.randn(1,h,13,8).mul(.2).bfloat16() for h in (32,4,4))
    incoming = torch.randn(1,13,32,8).bfloat16()
    if sparse:incoming[:,:-2] = 0
    module = cpu_module(torch);cpu = CPU(torch)
    def operation(q,k,v,go):return module._compute(cpu,q,k,v,None,go)
    original = module._compute(cpu,q,k,v,None,incoming)
    local = candidate.selected_vjp(operation,q,k,v,incoming,1,4)
    remote = candidate.selected_vjp(operation,q,k,v,incoming,0,1)
    actual = candidate.merge(torch,{**local,**remote},4)
    assert all(torch.equal(a,b) for a,b in zip(original,actual))
    with pytest.raises(AssertionError):candidate.merge(torch,local,4)
    zeros = candidate.merge(torch,candidate.selected_vjp(operation,q,k,v,torch.zeros_like(incoming),0,4),4)
    assert all(not x.count_nonzero() for x in zeros)
