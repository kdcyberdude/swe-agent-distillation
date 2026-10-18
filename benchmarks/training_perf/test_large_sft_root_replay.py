from types import SimpleNamespace
import pytest
import torch
from benchmarks.training_perf.large_sft_root_replay import replay
from benchmarks.training_perf.large_sft_root_replay_probe import validate_plan


def module():
    return SimpleNamespace(enable_moe_block=False,hidden_size_per_layer_input=0,
        layer_scalar=torch.tensor([.75],dtype=torch.bfloat16),
        post_attention_layernorm=lambda x:x,post_feedforward_layernorm=lambda x:x)


def test_preserves_separate_residual_roundings_scalar_and_source_storage():
    layer=module();root=torch.ones((1,1,5376),dtype=torch.bfloat16)
    branch=torch.full_like(root,2**-8);old=root.clone()
    with torch.no_grad():actual=replay(torch,layer,root,branch,branch)
    assert torch.equal(actual,torch.full_like(root,.75)) and torch.equal(root,old)
    # Combining the residual branches changes BF16 rounding even before scale.
    assert not torch.equal(actual,(root+(branch+branch))*layer.layer_scalar)
    assert actual.data_ptr()!=root.data_ptr()


def test_rejects_missing_decoder_branches_and_gradient_recording():
    root=torch.ones((1,1,5376),dtype=torch.bfloat16);layer=module()
    with pytest.raises(AssertionError):replay(torch,layer,root,root,root)
    with torch.no_grad():
        for field in ('enable_moe_block','hidden_size_per_layer_input'):
            layer=module();setattr(layer,field,True)
            with pytest.raises(AssertionError):replay(torch,layer,root,root,root)


def test_epilogue_probe_resource_contract():
    plan=dict(physical_gpus=[0,3],GPU_UUIDs=list(range(6)),layers=list(range(60)),tokens=[1,397,1024],
        patterns=['zero','normal','mixed_scale'],worker_seconds=180,updates=0,host_GiB=8,GPU_GiB=1)
    assert validate_plan(plan) is plan
    for key,value in (('physical_gpus',[0,6]),('tokens',[32768]),('GPU_GiB',2),('updates',1)):
        with pytest.raises(AssertionError):validate_plan({**plan,key:value})
