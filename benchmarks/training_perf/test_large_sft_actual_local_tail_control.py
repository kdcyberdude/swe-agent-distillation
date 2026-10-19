import builtins
import inspect
from types import FunctionType,SimpleNamespace

import pytest
import torch

from benchmarks.training_perf import large_sft_actual_local_tail_control as candidate


def test_native_tail_call_structure_preserves_values_and_restores_on_failure():
    calls=[]
    class MLP(torch.nn.Module):
        def forward(self,value):calls.append(value.shape[-2]);return value*2
    module=MLP();original=module.forward;policy=SimpleNamespace(text_model=SimpleNamespace(layers=[SimpleNamespace(mlp=module)]))
    inputs=torch.ones((1,32212,2),dtype=torch.bfloat16,requires_grad=True)
    with pytest.raises(RuntimeError,match='retained failure'):
        with candidate.tail_binding(torch,policy,0) as stats:
            output=module(inputs);gradient,=torch.autograd.grad(output,inputs,torch.ones_like(output))
            assert calls==[30720,1024,468]
            assert torch.equal(output,inputs*2) and torch.equal(gradient,torch.full_like(inputs,2))
            calls.clear();module(inputs[:,:1024]);assert calls==[1024]
            raise RuntimeError('retained failure')
    assert module.forward==original and stats['restored']


def test_real_compiler_retains_early_bridge_and_token_byte_gates():
    captured=[]
    def final(source,filename,mode):captured.append(source);return builtins.compile(source,filename,mode)
    compiler=FunctionType(candidate.compile_control.__code__,{**vars(candidate),
        'builtins':SimpleNamespace(compile=final)},'compile_control')
    compiler(inspect.getsource(candidate.parent.cached.parent.local.run),'actual_tail_control','exec')
    assert len(captured)==1;source=captured[0]
    assert "_native_tail_binding(torch,policy,plan['layer_index'])" in source
    assert "assert report['native_training_bridge']['passed'],'Standalone decoder differs from actual native training VJP'" in source
    for phrase in ('Full versus token layer output bytes differ','Full versus token layer input-gradient bytes differ',
                   'Full versus token layer LoRA-gradient accumulation bytes differ'):
        assert phrase in source


def test_real_composed_probe_keeps_the_private_tail_binding_namespace(monkeypatch,tmp_path):
    parent=candidate.parent;witness=[]
    monkeypatch.setattr(parent,'verify_case',lambda plan:None)
    monkeypatch.setattr(parent.diagnostics,'verify_checkpoint',lambda record:None)
    monkeypatch.setattr(parent.cached.parent.local,'_tail_witness',lambda helper:witness.append(helper),raising=False)
    def compiler(source,filename,mode):
        return compile('def run(plan,output):\n _tail_witness(_native_tail_binding)\n',filename,mode)
    monkeypatch.setattr(candidate,'compile_control',compiler)
    result=dict(native_training_bridge=dict(passed=True),execution=dict(value_cache=dict(GPU_MLP_capacity_bytes=0)))
    monkeypatch.setattr(parent.base,'read',lambda path:result)
    monkeypatch.setattr(parent.base,'write',lambda path,value:None)
    candidate.run(dict(checkpoint_identity={},layer_index=21,actual_native_case={'source':'actual'}),tmp_path)
    assert witness==[candidate.tail_binding]
