import torch
from safetensors.torch import load_file

from benchmarks.training_perf import large_sft_actual_first_stage_forward as candidate


def test_actual_boundary_comparison_retains_first_mismatch_without_changing_values(tmp_path):
    reference=torch.arange(16,dtype=torch.bfloat16).view(1,4,4)
    compare=candidate.Compare(torch,tmp_path,{5:reference});actual=reference[:,:2].clone()
    assert compare.observe(5,0,actual)
    changed=reference[:,2:].clone();changed[0,0,0]+=1
    assert not compare.observe(5,2,changed)
    assert len(compare.rows)==2 and compare.rows[1]['difference']['relative_L2']>0
    saved=load_file(str(tmp_path/'token_point5_start2.safetensors'))
    assert torch.equal(saved['actual'],changed) and torch.equal(saved['expected'],reference[:,2:])


def test_module_input_hook_preserves_execution_and_is_removed_on_exit():
    module=torch.nn.Identity();value=torch.ones((1,3,4),dtype=torch.bfloat16);calls=[]
    with candidate.input_hook(module,lambda actual:calls.append(actual) or True):
        assert module(value) is value
    assert calls==[value] and not module._forward_pre_hooks
