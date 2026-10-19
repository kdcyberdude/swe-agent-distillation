from copy import deepcopy
import hashlib
import json
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file,save_file

from benchmarks.training_perf import large_sft_fresh_native_quality_readout as reader
from benchmarks.training_perf import large_sft_replicated_state_export as shared


def fixture(output):
    parameters=[torch.nn.Parameter(torch.arange(256,dtype=torch.float32).reshape(32,8).to(torch.bfloat16)),
        torch.nn.Parameter(torch.zeros((8,32),dtype=torch.bfloat16))]
    names=['text_model.layers.0.self_attn.q_proj.lora_A.weight','text_model.layers.0.self_attn.q_proj.lora_B.weight']
    optimizer=SimpleNamespace(state={parameter:dict(step=torch.tensor(2.),exp_avg=torch.zeros_like(parameter),
        exp_avg_sq=torch.ones_like(parameter)) for parameter in parameters})
    shared.native.export_training_state(parameters,names,optimizer,output,0)
    state=json.loads((output/'rank0.training-state.json').read_text())
    digest=shared.digest(parameters,names,optimizer)
    state['shared_export']=dict(replica_tensor_sha256=[digest]*6)
    expected=hashlib.sha256()
    for parameter in parameters:expected.update(parameter.detach().contiguous().view(torch.uint8).numpy().tobytes())
    return state,expected.hexdigest(),digest


def test_saved_payload_matches_original_replica_hash_and_actual_adapter_bytes(tmp_path):
    state,adapter,replica=fixture(tmp_path)
    result=reader.payload(tmp_path,state,2)
    assert result['tensors']==8 and result['adapter_sha256']==adapter and result['replica_tensor_sha256']==replica
    assert result['all_adapter_and_Adam_payload_values_finite'] and result['exact_Adam_step']==2
    assert result['payload_sha256']==reader.base.sha(tmp_path/'rank0.training-state.safetensors')


@pytest.mark.parametrize('mutation',('wrong_step','missing_moment','nonfinite_moment','metadata_shape'))
def test_corrupted_adam_geometry_counters_or_values_cannot_qualify_payload(tmp_path,mutation):
    state,_,_=fixture(tmp_path);state=deepcopy(state)
    path=tmp_path/'rank0.training-state.safetensors';values=load_file(str(path))
    if mutation=='wrong_step':values['optimizer_0_step'].fill_(3.)
    if mutation=='missing_moment':values.pop('optimizer_1_exp_avg')
    if mutation=='nonfinite_moment':values['optimizer_0_exp_avg'][0,0]=float('nan')
    if mutation=='metadata_shape':state['tensors']['parameter_0']['global_shape']=[32,9]
    save_file(values,str(path))
    with pytest.raises((AssertionError,RuntimeError)):reader.payload(tmp_path,state,2)
