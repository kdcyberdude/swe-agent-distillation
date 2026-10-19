from types import SimpleNamespace

import pytest
import torch

from benchmarks.training_perf import large_sft_actual_local_retained_MLP_control as candidate


def test_original_native_retained_MLP_uses_pristine_chunks_without_checkpoint_and_restores():
    calls=[]
    class MLP(torch.nn.Module):
        @staticmethod
        def _original_forward(module,value):calls.append(value.shape[-2]);return value*2
        def forward(self,value):raise AssertionError('Factory checkpoint path must be replaced')
    module=MLP();old=module.forward;policy=SimpleNamespace(text_model=SimpleNamespace(layers=[SimpleNamespace(mlp=module)]))
    value=torch.ones((1,32212,2),dtype=torch.bfloat16,requires_grad=True)
    with pytest.raises(RuntimeError,match='retained failure'):
        with candidate.binding(torch,policy,0) as stats:
            result=module(value);gradient,=torch.autograd.grad(result,value,torch.ones_like(result))
            assert calls==[1024]*31+[468] and torch.equal(result,value*2) and torch.equal(gradient,torch.full_like(value,2))
            raise RuntimeError('retained failure')
    assert stats['restored'] and module.forward==old


def test_actual_composition_selects_native_retained_binding(monkeypatch,tmp_path):
    original=candidate.parent.parent;witness=[]
    monkeypatch.setattr(original,'verify_case',lambda plan:None)
    monkeypatch.setattr(original.diagnostics,'verify_checkpoint',lambda identity:None)
    monkeypatch.setattr(original.cached.parent.local,'_retained_witness',lambda helper:witness.append(helper),raising=False)
    monkeypatch.setattr(candidate.parent,'compile_control',lambda source,filename,mode:
        compile('def run(plan,output):\n _retained_witness(_native_tail_binding)\n',filename,mode))
    report=dict(native_training_bridge=dict(passed=True),execution=dict(value_cache=dict(GPU_MLP_capacity_bytes=0)))
    monkeypatch.setattr(original.base,'read',lambda path:report)
    monkeypatch.setattr(original.base,'write',lambda path,value:None)
    candidate.run(dict(checkpoint_identity={},layer_index=21,actual_native_case={'source':'actual'}),tmp_path)
    assert witness==[candidate.binding]
