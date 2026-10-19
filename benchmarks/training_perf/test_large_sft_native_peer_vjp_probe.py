import ast
import inspect

from benchmarks.training_perf import large_sft_native_peer_vjp_probe as probe


def test_native_peer_only_changes_device_selection_and_uses_original_matmul():
    original = inspect.getsource(probe.parent.run)
    source = probe.transform(original)
    ast.parse(source)
    for before,after in reversed(probe.SEAMS):source = source.replace(after,before,1)
    assert source == original
    class Matrix:
        def __matmul__(self,other):return ('original',self,other)
    left,right = Matrix(),Matrix()
    assert probe.matmul(None,left,right,None,tile=(64,128,32)) == ('original',left,right)
