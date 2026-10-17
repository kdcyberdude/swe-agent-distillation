import pytest
import torch

from benchmarks.training_perf import large_sft_graph_attention as candidate
from test_large_sft_joined_attention import CPU,cpu_module


@pytest.mark.parametrize('sparse',[False,True])
def test_independent_kv_partition_keeps_query_reduction_and_caller_owned_outputs(sparse):
    torch.manual_seed(919)
    q,k,v = (torch.randn(1,h,13,8).mul(.2).bfloat16() for h in (32,4,4))
    incoming = torch.randn(1,13,32,8).bfloat16()
    if sparse:incoming[:,:-2] = 0
    module = cpu_module(torch)
    cpu = CPU(torch)
    expected = module._compute(cpu,q,k,v,None,incoming)
    # This operation deliberately reuses its output buffers, as graph replay
    # does. Each copied partition and each caller result must survive reuse.
    buffers = None
    def operation(q,k,v,go):
        nonlocal buffers
        values = module._compute(cpu,q,k,v,None,go)
        if buffers is None:buffers = tuple(torch.empty_like(x) for x in values)
        for target,value in zip(buffers,values):target.copy_(value)
        return buffers
    actual = candidate.partitioned_vjp(torch,operation,q,k,v,incoming)
    retained = tuple(x.clone() for x in actual)
    zeros = candidate.partitioned_vjp(torch,operation,q,k,v,torch.zeros_like(incoming))
    assert all(torch.equal(x,y) for x,y in zip(actual,expected))
    assert all(torch.equal(x,y) for x,y in zip(actual,retained))
    assert all(not bool(x.count_nonzero()) for x in zeros)


def test_default_off_and_small_semantics_never_allocate_cuda_graphs():
    with pytest.raises(ValueError):candidate.create(None)
    marker = object()
    def compute(*args):return marker
    replay = candidate.Replay(None,compute)
    q = torch.zeros(1,8,13,8)
    assert replay(q,q,q,q) is marker
    assert replay.graph is None and replay.stats['captures'] == 0


def test_bounded_zero_check_covers_tile_boundaries_and_tail():
    from benchmarks.training_perf.large_sft_graph_probe import all_zero
    value = torch.zeros(1,4,513,8).transpose(1,2).contiguous().transpose(1,2)
    assert not value.is_contiguous() and all_zero((value,))
    for position in (0,255,256,511,512):
        value[:,:,position,0] = 1
        assert not all_zero((value,))
        value.zero_()
