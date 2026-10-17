import builtins
import inspect
from types import FunctionType,SimpleNamespace

import pytest

from benchmarks.training_perf import large_sft_actual_local_layer_diagnostic as candidate


def test_real_compiler_preserves_all_token_gates_and_records_rejected_status():
    captured=[]
    def compile_final(source,filename,mode):
        captured.append(source);return builtins.compile(source,filename,mode)
    compiler=FunctionType(candidate.compile_diagnostic.__code__,{**vars(candidate),
        'builtins':SimpleNamespace(compile=compile_final)},'compile_diagnostic')
    original=inspect.getsource(candidate.parent.cached.parent.local.run)
    compiler(original,'actual_case_diagnostic','exec')
    assert len(captured)==1;source=captured[0]
    assert "passed=report['native_training_bridge']['passed']" in source
    for gate in ("assert bits,'Full versus token layer output bytes differ'",
                 "assert bits,'Full versus token layer input-gradient bytes differ'",
                 "assert all(row['all_gradient_bytes'] for row in parameter_checks)"):
        assert gate in source
    assert "report['checkpoint_layer_scalars']=_scalar_proof" in source
    assert '_actual_case.adapter_digest(torch,policy,plan)' in source


def test_original_outer_bridge_rejection_remains_after_diagnostic_byte_work(monkeypatch,tmp_path):
    parent=candidate.parent;calls=[]
    monkeypatch.setattr(parent,'verify_case',lambda plan:None)
    monkeypatch.setattr(parent.diagnostics,'verify_checkpoint',lambda identity:None)
    report=dict(native_training_bridge=dict(passed=False),complete=True,passed=False,
        token_replay_byte_checks_complete=True,execution=dict(value_cache=dict(GPU_MLP_capacity_bytes=0)))
    path=tmp_path/'result.json';path.write_text('{}')
    monkeypatch.setattr(parent.cached.parent.local,'_diagnostic_witness',lambda helper:calls.append(helper),raising=False)
    def compiler(source,filename,mode):
        calls.append('token byte diagnostics')
        return compile('def run(plan,output):\n _diagnostic_witness(_retain_token_tensors)\n',filename,mode)
    monkeypatch.setattr(candidate,'compile_diagnostic',compiler)
    monkeypatch.setattr(parent.base,'read',lambda path:report)
    monkeypatch.setattr(parent.base,'write',lambda path,value:None)
    with pytest.raises(AssertionError):candidate.run(dict(checkpoint_identity={},layer_index=21),tmp_path)
    assert calls==['token byte diagnostics',candidate.retain]
    assert report['passed'] is False and report['admitted'] is False and report['diagnostic_only'] is True


def test_retained_diagnostic_tensors_preserve_actual_and_reference_bytes(tmp_path):
    import torch
    from safetensors.torch import load_file
    actual=torch.tensor([[1.,-2.,3.]],dtype=torch.bfloat16);expected=actual.clone();expected[0,1]=-2.125
    candidate.retain(torch,tmp_path,'backward1024',dict(actual=actual,expected=expected))
    result=load_file(str(tmp_path/'token_backward1024.safetensors'))
    assert torch.equal(result['actual'].view(torch.int16),actual.view(torch.int16))
    assert torch.equal(result['expected'].view(torch.int16),expected.view(torch.int16))
