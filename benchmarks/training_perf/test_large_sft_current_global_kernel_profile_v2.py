import ast
from types import SimpleNamespace

import pytest

from benchmarks.training_perf import large_sft_current_global_kernel_profile_v2 as candidate


def test_fill_scope_restores_nested_controls_and_failures():
    setting=SimpleNamespace(fill_uninitialized_memory=True)
    torch=SimpleNamespace(utils=SimpleNamespace(deterministic=setting))
    with pytest.raises(RuntimeError):
        with candidate.fill(torch,False):
            assert setting.fill_uninitialized_memory is False
            with candidate.fill(torch,True):assert setting.fill_uninitialized_memory is True
            assert setting.fill_uninitialized_memory is False
            raise RuntimeError('retained profile failure')
    assert setting.fill_uninitialized_memory is True


def test_real_profile_keeps_true_control_in_warmup_and_preparation_outside_profiler():
    source=candidate.source();tree=ast.parse(source)
    warm=next(n for n in ast.walk(tree) if isinstance(n,ast.For) and isinstance(n.target,ast.Name) and n.target.id=='warm_index')
    assert ast.unparse(warm.body[0])=='calls.prepare(label)'
    assert isinstance(warm.body[1],ast.With) and ast.unparse(warm.body[1].items[0].context_expr)=='_fill(torch, warm_index == 0)'
    profiled=next(n for n in ast.walk(tree) if isinstance(n,ast.With) and any('torch.profiler.profile' in ast.unparse(i.context_expr) for i in n.items))
    assert not any(isinstance(n,ast.Call) and ('prepare' in ast.unparse(n.func) or '_fill' in ast.unparse(n.func)) for n in ast.walk(profiled))
    assert "assert bits,'Profiled current-provider values differ from warm native control'" in source
