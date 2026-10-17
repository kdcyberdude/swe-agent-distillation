"""Trace wrappers preserve async math, ownership, strides and explicit fences."""
import ast
import inspect

from benchmarks.training_perf import small_sft_head_pair_profile as candidate
from benchmarks.training_perf import small_sft_head_pair_profile_probe as probe
from benchmarks.training_perf import test_small_sft_head_pair_batched as batched_test


def test_scoped_requests_and_providers_preserve_full_protocol(monkeypatch):
    monkeypatch.setattr(batched_test,'candidate',candidate)
    batched_test.test_singleton_batch_preserves_full_async_protocol(monkeypatch)


def test_probe_preserves_execute_calls_and_explicit_cuda_fences():
    source=inspect.getsource(probe.parent.main)
    changed=probe.rewrite(source)
    def calls(text):
        tree=ast.parse(text)
        return {name:sum(isinstance(node,ast.Call) and
            ((isinstance(node.func,ast.Name) and node.func.id==name) or
             (isinstance(node.func,ast.Attribute) and node.func.attr==name))
            for node in ast.walk(tree)) for name in ('execute','synchronize','record')}
    assert calls(source)==calls(changed)
    assert 'gc.callbacks.append(collect_gc)' in changed and 'gc.callbacks.remove(collect_gc)' in changed
    assert 'diagnostic_timing=True' in changed and 'range(7)' in changed
    compile(changed,'profile_probe','exec')
