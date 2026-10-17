import builtins
import inspect
import json
from types import FunctionType,SimpleNamespace

import pytest

from benchmarks.training_perf import large_sft_actual_local9_architecture_probe as candidate


def test_actual_composed_compiler_selects_gpu0_without_changing_native_or_token_gates():
    captured=[]
    def compile_final(source,filename,mode):
        captured.append(source);return builtins.compile(source,filename,mode)
    compiler=FunctionType(candidate.compile_architecture.__code__,{**vars(candidate),
        'builtins':SimpleNamespace(compile=compile_final)},'compile_architecture')
    compiler(inspect.getsource(candidate.actual.cached.parent.local.run),'actual9_architecture','exec')
    assert len(captured)==1;source=captured[0]
    assert 'assert card in (0,2)' in source and 'cap=(28 if card==0 else 23)' in source
    assert "layer.Layer(torch,policy,plan['layer_index'],native,total,positions)" in source
    assert "passed=report['native_training_bridge']['passed']" in source
    assert "assert bits,'Full versus token layer output bytes differ'" in source
    assert "assert bits,'Full versus token layer input-gradient bytes differ'" in source
    assert "assert all(row['all_gradient_bytes'] for row in parameter_checks)" in source
    assert 'expected_gx,*expected_gp=torch.autograd.grad' in source
    assert '_actual_case.adapter_digest(torch,policy,plan)' in source


def test_layer9_case_verifies_bound_native_records_and_rejects_stale_or_wrong_device(tmp_path):
    base=candidate.actual.base
    blob=tmp_path/'tensor';blob.write_bytes(b'bound actual native tensors')
    ref=dict(path=str(blob),sha256=base.sha(blob))
    acceptance=tmp_path/'acceptance.json';acceptance.write_text(json.dumps(dict(passed=True,native_state_and_norm_loss_parity=True)))
    record=dict(layer=9,document=2,total_tokens=32212,checkpoint_identity={},
        initial_adapter_sha256='048a222b1920eb22a0d468baff7555a61acd1a46b67aba97bf82df6ef4dad5f8',
        tensors=dict(root=ref,incoming=ref,input_gradient=ref),native_parameter_gradients=ref,
        native_chain_acceptance=dict(path=str(acceptance),sha256=base.sha(acceptance)))
    path=tmp_path/'case.json';path.write_text(json.dumps(record))
    plan=dict(actual_native_case=dict(path=str(path),sha256=base.sha(path)),layer_index=9,physical_gpu=0,checkpoint_identity={})
    candidate.verify_case(plan)
    with pytest.raises(AssertionError):candidate.verify_case(dict(plan,physical_gpu=6))
    with pytest.raises(AssertionError):candidate.verify_case(dict(plan,layer_index=21))
    blob.write_bytes(b'mutated actual input')
    with pytest.raises(AssertionError):candidate.verify_case(plan)
