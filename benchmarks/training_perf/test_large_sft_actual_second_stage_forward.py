import pytest
import torch

from benchmarks.training_perf import large_sft_actual_second_stage_forward as candidate


def test_architecture_control_keeps_identical_stage_and_host_cache_contract():
    controls=[candidate.configuration(dict(physical_gpu=gpu,worker_seconds=240)) for gpu in (0,2)]
    assert all(row['indices']==list(range(9,21)) and row['GPU_MLP']==[] for row in controls)
    assert [row['cap'] for row in controls]==[28*2**30,23*2**30]
    with pytest.raises(AssertionError):candidate.configuration(dict(physical_gpu=6,worker_seconds=240))


def test_native_case_authority_remains_gpu2_without_overwriting_execution_device(monkeypatch):
    seen=[];plan=dict(physical_gpu=0,worker_seconds=240)
    monkeypatch.setattr(candidate.actual,'verify_case',lambda value:seen.append(value))
    candidate.verify_reference_case(plan)
    assert seen==[dict(physical_gpu=2,worker_seconds=240)] and plan['physical_gpu']==0


def test_actual_boundary_runner_covers_natural_tail_and_reports_output_difference(tmp_path):
    root=torch.arange(2051,dtype=torch.bfloat16).view(1,2051,1);original=root.clone();calls=[]
    class Execution:
        def forward(self,value,start):
            calls.append((start,value.shape[1]));result=value+3
            if start==1024:result=result+16
            return result
    compare=candidate.parent.Compare(torch,tmp_path,{9:root,21:root+3});published=[]
    candidate.forward_blocks(Execution(),root,compare,lambda:published.append(len(compare.rows)))
    assert calls==[(0,1024),(1024,1024),(2048,3)] and published==[2,4,6]
    assert torch.equal(root,original)
    assert [row['all_bytes'] for row in compare.rows]==[True,True,True,False,True,True]
    assert (tmp_path/'token_point21_start1024.safetensors').exists()
