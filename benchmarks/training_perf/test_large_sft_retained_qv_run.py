import ast
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from benchmarks.training_perf import large_sft_retained_qv_run as candidate


@pytest.mark.parametrize('nonzero_B',[False,True])
def test_original_checkpoint_and_retained_graph_all_parameter_and_input_bytes(nonzero_B,monkeypatch):
    path=Path(candidate.__file__).parents[2]/'grpo_workstation_lab/adapters/qat_recomputed_qv_norm_policy_v1.py'
    text=path.read_text();tree=ast.parse(text)
    node=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='RecomputedLoRA')
    method=next(n for n in node.body if isinstance(n,ast.FunctionDef) and n.name=='forward')
    import textwrap,linecache
    original=textwrap.dedent(''.join(text.splitlines(True)[method.lineno-1:method.end_lineno]))
    filename=str(path)+':CPU_contract'
    linecache.cache[filename]=(len(original),None,original.splitlines(True),filename)
    namespace=dict(torch=torch,checkpoint=checkpoint)
    exec(compile(original,filename,'exec'),namespace)
    baseline=namespace['forward'];selected={**namespace}
    exec(compile(candidate.source(baseline),'retained QV','exec'),selected)
    monkeypatch.setitem(sys.modules,'qat_chunked_qv_policy_v1',SimpleNamespace(TOKEN_CHUNK=1024))
    torch.manual_seed(13)
    x=torch.randn(1,1031,64).bfloat16();a=torch.randn(32,64).bfloat16()
    b=torch.randn(96,32).bfloat16() if nonzero_B else torch.zeros(96,32,dtype=torch.bfloat16)
    weight=torch.randn(96,64).bfloat16();incoming=torch.randn(1,1031,96).bfloat16()
    def arm(function):
        inputs=x.clone().requires_grad_();aa=torch.nn.Parameter(a.clone());bb=torch.nn.Parameter(b.clone())
        def expression(self,part):
            delta=torch.nn.functional.linear(torch.nn.functional.linear(part,aa),bb)*2.
            return torch.nn.functional.linear(part,weight)+delta
        module=SimpleNamespace(_original_forward=expression)
        value=function(module,inputs)
        gradients=torch.autograd.grad(value,(inputs,aa,bb),incoming)
        return value,*gradients
    for actual,expected in zip(arm(selected['forward']),arm(baseline)):
        assert torch.equal(actual.view(torch.int16),expected.view(torch.int16))


def test_scope_restores_MLP_binding_after_failure():
    original=candidate.parent.paired.group1.mlp_binding
    with pytest.raises(RuntimeError,match='retained failure'):
        with candidate.scoped():raise RuntimeError('retained failure')
    assert candidate.parent.paired.group1.mlp_binding is original
