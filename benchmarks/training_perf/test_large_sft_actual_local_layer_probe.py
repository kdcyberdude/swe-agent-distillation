import hashlib
import json
from types import CodeType

import pytest
import torch
from safetensors.torch import save_file

from benchmarks.training_perf import large_sft_actual_local_layer_probe as candidate


def test_actual_composed_source_uses_canonical_actual_case_and_host_cache(monkeypatch,tmp_path):
    compiled=[];witnesses=[];checks=[];original_compile=candidate.compile_actual
    def capture(source,filename,mode):
        actual=original_compile(source,filename,mode)
        run=next(value for value in actual.co_consts if isinstance(value,CodeType) and value.co_name=='run')
        assert '_actual_case' in run.co_names and '_verify_checkpoint_scalars' in run.co_names
        assert 'layer_index' in run.co_consts and 'native_training_bridge' in run.co_consts
        compiled.append(actual)
        return compile('def run(plan,output):\n _witness(layer.Layer,_actual_case,_verify_checkpoint_scalars,__doc__)\n',filename,mode)
    monkeypatch.setattr(candidate,'compile_actual',capture)
    monkeypatch.setattr(candidate,'verify_case',lambda plan:checks.append('actual case'))
    monkeypatch.setattr(candidate.diagnostics,'verify_checkpoint',lambda identity:checks.append('checkpoint'))
    monkeypatch.setattr(candidate.cached.parent.local,'_witness',lambda *args:witnesses.append(args),raising=False)
    result=dict(native_training_bridge=dict(passed=True),execution=dict(value_cache=dict(GPU_MLP_capacity_bytes=0)))
    monkeypatch.setattr(candidate.base,'read',lambda path:result)
    monkeypatch.setattr(candidate.base,'write',lambda path,value:None)
    candidate.run(dict(layer_index=21,checkpoint_identity={},actual_native_case={'source':'retained'}),tmp_path)
    assert checks==['actual case','checkpoint'] and len(compiled)==1
    constructor,helper,verifier,scope=witnesses[0]
    assert constructor.func is candidate.production.LocalLayer and constructor.keywords==dict(GPU_MLP=False)
    assert helper.load_tensor is candidate.load_tensor and helper.bridge is candidate.bridge
    assert verifier is candidate.canonical.verify
    assert scope==candidate.__doc__


def test_bridge_rejects_a_single_native_training_gradient_byte_difference(tmp_path):
    names=['self_attn.q_proj.lora_A.weight','self_attn.q_proj.lora_B.weight',
        'self_attn.v_proj.lora_A.weight','self_attn.v_proj.lora_B.weight']
    gx=torch.tensor([[[1.,2.,3.,4.]]],dtype=torch.bfloat16)
    gradients=[torch.tensor([index,-index],dtype=torch.bfloat16) for index in range(4)]
    input_path=tmp_path/'input.safetensors';save_file(dict(input_gradient=gx),str(input_path))
    gradient_path=tmp_path/'parameters.safetensors';save_file({f'gradient_{i}':value for i,value in enumerate(gradients)},str(gradient_path))
    case=tmp_path/'case.json';case.write_text(json.dumps(dict(layer=21,tensors=dict(input_gradient=dict(path=str(input_path))),
        native_parameter_gradients=dict(path=str(gradient_path)),
        parameters=[dict(name='text_model.layers.21.'+name,key=f'gradient_{index}') for index,name in enumerate(names)])))
    plan=dict(actual_native_case=dict(path=str(case)));selected=[(name,None) for name in names]
    assert candidate.bridge(torch,plan,gx,selected,gradients)['passed']
    changed=gx.clone();changed[0,0,0]=1.125
    report=candidate.bridge(torch,plan,changed,selected,gradients)
    assert not report['passed'] and report['actual_native_input_gradient']['relative_L2']>0
    altered=[value.clone() for value in gradients];altered[-1][0]+=1
    assert not candidate.bridge(torch,plan,gx,selected,altered)['passed']


def test_actual_fixture_requires_bound_acceptance_and_immutable_tensor_bytes(tmp_path):
    def ref(path):return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    tensor=tmp_path/'tensor';tensor.write_bytes(b'retained actual bytes')
    acceptance=tmp_path/'acceptance.json';acceptance.write_text(json.dumps(dict(passed=True,native_state_and_norm_loss_parity=True)))
    data=dict(layer=21,document=2,total_tokens=32212,checkpoint_identity={'native':'checkpoint'},
        initial_adapter_sha256='048a222b1920eb22a0d468baff7555a61acd1a46b67aba97bf82df6ef4dad5f8',
        tensors={kind:ref(tensor) for kind in ('root','incoming','input_gradient')},
        native_parameter_gradients=ref(tensor),native_chain_acceptance=ref(acceptance))
    case=tmp_path/'case.json';case.write_text(json.dumps(data))
    plan=dict(actual_native_case=ref(case),layer_index=21,physical_gpu=2,checkpoint_identity=data['checkpoint_identity'])
    candidate.verify_case(plan)
    with pytest.raises(AssertionError):candidate.verify_case({**plan,'native_control_result':'old proxy'})
    tensor.write_bytes(b'changed bytes')
    with pytest.raises(AssertionError):candidate.verify_case(plan)
