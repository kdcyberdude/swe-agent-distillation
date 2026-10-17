from types import SimpleNamespace

import pytest
import torch

from benchmarks.training_perf import large_sft_actual_local9_group_forward as candidate


def test_all_joined_group_shapes_reach_store_with_content_bound_descriptor():
    calls=[];original=lambda x,w,s,*args,**kwargs:x+1
    marlin=SimpleNamespace(apply_gptq_marlin_linear=original)
    class Store:
        def operation(self,function,inputs,descriptor):
            calls.append(descriptor);return function(inputs,descriptor)
    value=torch.ones((1,2,4),dtype=torch.bfloat16)
    weight=torch.ones((2,2),dtype=torch.int32);scales=torch.ones((2,2),dtype=torch.bfloat16)
    with candidate.group_binding(torch,marlin,Store()):
        for n,k in sorted(candidate.SHAPES):
            actual=marlin.apply_gptq_marlin_linear(value,weight,scales,output_size_per_partition=n,
                input_size_per_partition=k,use_fp32_reduce=True,input_dtype=torch.bfloat16)
            assert torch.equal(actual,value+1)
    assert marlin.apply_gptq_marlin_linear is original and len(calls)==4
    assert {tuple(row['shape']) for row in calls}==candidate.SHAPES
    assert all(len(row['packed_weight_sha256'])==len(row['scale_sha256'])==64 for row in calls)


def test_prepared_weight_mutation_changes_cache_identity_and_hook_restores_on_failure():
    rows=[];marlin=SimpleNamespace(apply_gptq_marlin_linear=lambda x,*args,**kwargs:x)
    original=marlin.apply_gptq_marlin_linear
    store=SimpleNamespace(operation=lambda f,x,s:rows.append(s) or f(x,s))
    value=torch.ones((1,2,4),dtype=torch.bfloat16);weight=torch.zeros((2,2),dtype=torch.int32);scales=torch.ones((2,2),dtype=torch.bfloat16)
    kwargs=dict(output_size_per_partition=16384,input_size_per_partition=5376,use_fp32_reduce=True,input_dtype=torch.bfloat16)
    with pytest.raises(RuntimeError):
        with candidate.group_binding(torch,marlin,store):
            marlin.apply_gptq_marlin_linear(value,weight,scales,**kwargs)
            weight.add_(1);marlin.apply_gptq_marlin_linear(value,weight,scales,**kwargs)
            raise RuntimeError('retained failure')
    assert rows[0]['packed_weight_sha256']!=rows[1]['packed_weight_sha256']
    assert marlin.apply_gptq_marlin_linear is original
