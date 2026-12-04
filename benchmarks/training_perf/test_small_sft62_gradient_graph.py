from types import SimpleNamespace

import pytest
import torch

import small_sft62_gradient_batch as native
import small_sft62_gradient_graph as graph


@pytest.mark.parametrize('trajectory',[False,True])
def test_fixed_views_preserve_current_bytes_native_FP64_tree_and_active_flags(trajectory):
    rng=torch.Generator().manual_seed(710)
    for step in range(3):
        values=[torch.randn(32,1536,generator=rng,dtype=torch.bfloat16),torch.randn(1536,32,generator=rng,dtype=torch.bfloat16)]
        if step==0:values[0].zero_()
        names=['lora_A.actual_shape','lora_B.actual_shape'];flat=torch.cat([g.view(-1) for g in values])
        fixed=graph.views(flat,values)
        norm,flags=graph.checks(torch,fixed,names,trajectory,'cpu')
        reference=native.native(torch,[SimpleNamespace(grad=g) for g in values],names,trajectory,1,'cpu')
        assert torch.equal(norm,reference[1])
        assert all(flags[:2]) and int(flags[2:].sum())==reference[3]
        assert all(torch.equal(a,b) for a,b in zip(values,fixed))


def test_nonfinite_flags_remain_data_dependent_after_static_view_creation():
    values=[torch.ones(7,3,dtype=torch.bfloat16)];flat=torch.ones(21,dtype=torch.bfloat16)
    fixed=graph.views(flat,values)
    assert bool(graph.checks(torch,fixed,['lora_A'],True,'cpu')[1][0])
    flat[3]=float('nan')
    assert not bool(graph.checks(torch,fixed,['lora_A'],True,'cpu')[1][0])
    with pytest.raises(ValueError,match='Exact gradient storage'):graph.views(torch.ones(22),values)
