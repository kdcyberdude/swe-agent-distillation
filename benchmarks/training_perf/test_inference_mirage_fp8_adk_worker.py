import copy

import pytest
import torch

from benchmarks.training_perf.inference_mirage_fp8_adk_worker import fake_mm,select


def qualified():
    row=dict(arch=120,m=5,n=5120,k=17408,passed=True,finite=True,native_BF16_identical=True,
             audit=True,cold_speedup=1.2)
    for name in ('native_error','candidate_error','fresh_stream_error','graph_replay_error'):
        row[name]=dict(relative_l2=.002,max_error_over_reference_rms=.01)
    return dict(completed=True,minimum_cold_speedup=1.1,device_counter_snapshots_passed=True,selected=[row])


def test_replay_instrumentation_and_frozen_numeric_speed_gates_are_required():
    q=qualified();assert select(q,120)[5,5120,17408]['cold_speedup']==1.2
    assert select(q,89)=={}
    for key,value in [('cold_speedup',1.099),('audit',False),('native_BF16_identical',False)]:
        changed=copy.deepcopy(q);changed['selected'][0][key]=value
        with pytest.raises(ValueError,match='unqualified'):select(changed,120)
    changed=copy.deepcopy(q);changed['selected'][0]['candidate_error']['relative_l2']=float('nan')
    with pytest.raises(ValueError,match='unqualified'):select(changed,120)
    q['device_counter_snapshots_passed']=False
    with pytest.raises(ValueError,match='instrumented'):select(q,120)


def test_fake_operator_preserves_bf16_output_for_fp8_inputs():
    a=torch.empty(5,256,dtype=torch.float8_e4m3fn);w=torch.empty(128,256,dtype=a.dtype)
    result=fake_mm(a,w,None,None,None,None,None,'fixture')
    assert result.shape==(5,128) and result.dtype==torch.bfloat16
