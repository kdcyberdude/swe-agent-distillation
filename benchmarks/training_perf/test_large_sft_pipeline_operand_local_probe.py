import builtins
import inspect
import json
from types import FunctionType,SimpleNamespace

import pytest

from benchmarks.training_perf import large_sft_pipeline_operand_local_probe as candidate


def test_composed_native_decoder_uses_actual_candidate_operands_and_original_byte_gates():
    captured=[]
    def final(source,filename,mode):
        captured.append(source);return builtins.compile(source,filename,mode)
    compiler=FunctionType(candidate.compile_probe.__code__,{**vars(candidate),
        'builtins':SimpleNamespace(compile=final)},'compile_probe')
    compiler(inspect.getsource(candidate.actual.cached.parent.local.run),'actual_candidate','exec')
    assert len(captured)==1;source=captured[0]
    assert 'assert card==3' in source and 'cap=(28 if card==5 else 23)' in source
    assert "root=_actual_case.load_tensor(plan,'root').cuda()" in source
    assert "incoming=_actual_case.load_tensor(plan,'incoming').cuda()" in source
    assert "layer.Layer(torch,policy,plan['layer_index'],native,total,positions)" in source
    assert "passed=report['native_training_bridge']['passed']" in source
    assert "assert bits,'Full versus token layer output bytes differ'" in source
    assert "assert bits,'Full versus token layer input-gradient bytes differ'" in source
    assert "assert all(row['all_gradient_bytes'] for row in parameter_checks)" in source
    assert 'expected_gx,*expected_gp=torch.autograd.grad' in source


def test_candidate_case_requires_unchanged_rejected_gradients_and_exact_bound_operands(tmp_path):
    base=candidate.base;blob=tmp_path/'tensor';blob.write_bytes(b'actual candidate operands')
    ref=dict(path=str(blob),sha256=base.sha(blob))
    readout=tmp_path/'readout.json';readout.write_text(json.dumps(dict(
        all6_capture_scopes_complete_and_restored=True,all6_raw_gradients_and_failed_gate_exact_old_v7=True)))
    data=dict(schema='large_sft_actual_pipeline_local_case_v1',layer=27,document=2,total_tokens=32212,
        checkpoint_identity={},initial_adapter_sha256='048a222b1920eb22a0d468baff7555a61acd1a46b67aba97bf82df6ef4dad5f8',
        tensors=dict(root=ref,incoming=ref,input_gradient=ref),native_parameter_gradients=ref,
        pipeline_capture_readout=dict(path=str(readout),sha256=base.sha(readout)))
    path=tmp_path/'case.json';path.write_text(json.dumps(data))
    plan=dict(actual_native_case=dict(path=str(path),sha256=base.sha(path)),layer_index=27,physical_gpu=3,checkpoint_identity={})
    candidate.verify_case(plan)
    with pytest.raises(AssertionError):candidate.verify_case(dict(plan,physical_gpu=2))
    with pytest.raises(AssertionError):candidate.verify_case(dict(plan,layer_index=21))
    blob.write_bytes(b'changed actual operands')
    with pytest.raises(AssertionError):candidate.verify_case(plan)
