from types import SimpleNamespace

import numpy as np
import pytest
import torch

import inference_e2b_native_state as probe


def test_tensor_hashes_preserve_dtype_bits_and_detect_parameter_and_buffer_changes():
    model=torch.nn.Linear(3,2,bias=False,dtype=torch.bfloat16);model.register_buffer('scalar',torch.tensor(3.))
    with torch.no_grad():model.weight.copy_(torch.arange(6).reshape(2,3))
    before=model.weight.clone();rows=probe.tensor_records(model);assert torch.equal(before,model.weight)
    assert {r['kind'] for r in rows}=={'parameter','buffer'} and next(r for r in rows if r['name']=='weight')['bytes']==12
    assert probe.tensor_records(model)==rows
    with torch.no_grad():model.weight[0,0]=1;model.scalar.fill_(4)
    changed=probe.tensor_records(model)
    assert [r['sha256'] for r in changed]!=[r['sha256'] for r in rows]
    assert all(a['dtype']==b['dtype'] and a['shape']==b['shape'] for a,b in zip(rows,changed,strict=True))


def test_logical_buffers_report_retired_matching_rows_without_exporting_unmatched_data():
    values=np.full((3,16),-123456,dtype=np.int32);values[0,:5]=[1,2,3,4,5];values[1,:5]=[1,2,3,9,9]
    batch=SimpleNamespace(token_ids_cpu=values,num_prompt_tokens=[3,3,0],num_tokens_no_spec=[5,5,0],num_reqs=0)
    result=probe.logical_input_snapshot(batch,[1,2,3],[4,5,106]);assert result['active_request_count']==0
    assert len(result['matching_slots'])==2
    assert [r['own_prompt_and_consumed_response_prefix_match'] for r in result['matching_slots']]==[True,False]
    assert all('tokens' not in r and 'raw' not in r for r in result['matching_slots'])
    assert probe.logical_input_snapshot(batch,[7,8],[106])['matching_slots']==[]
    with pytest.raises(ValueError):probe.logical_input_snapshot(batch,[1]*17,[106])


def test_settings_whitelist_excludes_authentication_fields():
    names=['model_config','parallel_config','cache_config','scheduler_config','compilation_config','kernel_config']
    config=SimpleNamespace(**{name:SimpleNamespace(hf_token='secret-never-export',dtype=torch.bfloat16) for name in names},reasoning_config=None)
    result=probe.public_settings(SimpleNamespace(vllm_config=config))
    assert 'secret-never-export' not in str(result) and result['model_config']['dtype']=='torch.bfloat16'


def v2_state():
    values=torch.full((3,16),-123456,dtype=torch.int32);values[0,:6]=torch.tensor([1,2,3,4,5,106]);values[1,:6]=torch.tensor([1,2,3,9,9,106])
    return SimpleNamespace(all_token_ids=SimpleNamespace(gpu=values),prompt_len=SimpleNamespace(np=np.array([3,3,0])),
        total_len=SimpleNamespace(gpu=torch.tensor([6,6,0],dtype=torch.int32)),num_computed_tokens=SimpleNamespace(gpu=torch.tensor([5,5,0],dtype=torch.int32)),num_reqs=0)


def test_v2_logical_UVA_or_GPU_buffer_matches_own_prefix_without_mutation():
    state=v2_state();before=state.all_token_ids.gpu.clone();result=probe.logical_input_snapshot_v2(state,[1,2,3],[4,5,106])
    assert result['active_request_count']==0 and torch.equal(before,state.all_token_ids.gpu)
    assert len(result['matching_slots'])==2
    assert [r['own_prompt_and_consumed_response_prefix_match'] for r in result['matching_slots']]==[True,False]
    assert [r['own_prompt_and_full_response_prefix_match'] for r in result['matching_slots']]==[True,False]
    assert result['matching_slots'][0]['declared_computed_tokens']==5 and result['matching_slots'][0]['declared_tokens_no_spec']==6
    assert '-123456' not in str(result) and all('tokens' not in r and 'raw' not in r for r in result['matching_slots'])


def test_v2_absent_match_and_invalid_bounds_do_not_export_unmatched_data():
    state=v2_state();assert probe.logical_input_snapshot_v2(state,[7,8],[106])['matching_slots']==[]
    for prompt,generated in [([],[2]),([1],[]),([1]*16,[2,3])]:
        with pytest.raises(ValueError):probe.logical_input_snapshot_v2(state,prompt,generated)


def test_runner_dispatch_reads_V2_buffers_without_assuming_V1_attributes():
    state=v2_state();runner=SimpleNamespace(req_states=state,input_buffers=SimpleNamespace(input_ids=torch.tensor([5],dtype=torch.int32)))
    worker=SimpleNamespace(use_v2_model_runner=True,model_runner=runner)
    logical,first=probe.runner_input_snapshot(worker,[1,2,3],[4,5,106]);assert first==5 and logical['matching_slots'][0]['own_prompt_and_consumed_response_prefix_match']
    batch=SimpleNamespace(token_ids_cpu=np.array([[1,2,3,4,5]],dtype=np.int32),num_prompt_tokens=[3],num_tokens_no_spec=[5],num_reqs=0)
    worker=SimpleNamespace(use_v2_model_runner=False,model_runner=SimpleNamespace(input_batch=batch,input_ids=SimpleNamespace(gpu=torch.tensor([5]))))
    logical,first=probe.runner_input_snapshot(worker,[1,2,3],[4,5,106]);assert first==5 and logical['matching_slots'][0]['own_prompt_and_consumed_response_prefix_match']


def test_non_target_workers_do_not_copy_model_state():
    worker=SimpleNamespace(e2b_native_identity=lambda:dict(uuid='GPU-other'))
    assert probe.E2BNativeStateProbe.e2b_native_state(worker,'GPU-target',[1],[2])==dict(uuid='GPU-other',skipped=True)


@pytest.mark.parametrize('change',[dict(enforce_eager=True),dict(quantization='fp8'),dict(pipeline_parallel=6)])
def test_target_wrong_policy_rejected_before_GPU_readback(change):
    uuid='GPU-5e863c21-e0f3-44d3-5f6e-806a9e1efb67'
    identity=dict(uuid=uuid,dtype='torch.bfloat16',quantization=None,context_length=32768,seed=42,enforce_eager=False,tensor_parallel=1,pipeline_parallel=1)|change
    worker=SimpleNamespace(e2b_native_identity=lambda:identity)
    with pytest.raises(ValueError,match='original BF16'):probe.E2BNativeStateProbe.e2b_native_state(worker,uuid,[1],[2])
