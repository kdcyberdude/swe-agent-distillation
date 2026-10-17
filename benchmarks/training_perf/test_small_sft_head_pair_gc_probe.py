"""Passive GC diagnostics preserve the unprofiled execution and device fences."""
import ast
import inspect

from benchmarks.training_perf import small_sft_head_pair_gc_probe as probe


def test_passive_gc_windows_preserve_math_fences_and_native_collection():
    source = inspect.getsource(probe.parent.main)
    changed = probe.rewrite(source)
    def calls(text):
        tree = ast.parse(text)
        return {name: sum(isinstance(node, ast.Call) and (
            isinstance(node.func, ast.Name) and node.func.id == name or
            isinstance(node.func, ast.Attribute) and node.func.attr == name)
            for node in ast.walk(tree)) for name in ('execute', 'synchronize', 'record', 'collect', 'disable', 'freeze')}
    assert calls(source) == calls(changed)
    assert 'torch.profiler' not in changed
    assert 'gc.callbacks.append(collect_gc)' in changed
    assert 'finally:\n            gc.callbacks.remove(collect_gc)' in changed
    assert changed.count('sample_windows.append(') == 1 and 'range(7)' in changed
    compile(changed, 'unprofiled_gc_probe', 'exec')
