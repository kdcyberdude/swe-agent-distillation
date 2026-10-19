import ast
from pathlib import Path
import symtable
from types import SimpleNamespace

import pytest

from benchmarks.training_perf import large_sft_local_KV_ring_probe_v2 as candidate


def test_actual_compiler_binding_keeps_reporting_module_global():
    def operation(source):return symtable.symtable(source,'generated operation','exec').get_children()[0]
    old=operation(candidate.parent.operation_source());new=operation(candidate.operation_source())
    assert old.lookup('base').is_local()
    assert next(c for c in old.get_children() if c.get_name()=='publish').lookup('base').is_free()
    assert new.lookup('base').is_global() and new.lookup('ring_start').is_local()
    assert next(c for c in new.get_children() if c.get_name()=='publish').lookup('base').is_global()
    assert candidate.operation_source().replace('ring_start','base')==candidate.parent.operation_source()


def test_original_nested_reporter_executes_after_corrected_window_assignment():
    writes=[]
    def execute(source):
        function=ast.parse(source).body[0]
        reporter=next(n for n in function.body if isinstance(n,ast.FunctionDef) and n.name=='publish')
        assignment=next(n for n in function.body if isinstance(n,ast.Assign)
            and isinstance(n.targets[0],ast.Name) and n.targets[0].id in ('base','ring_start'))
        # Execute the actual reporter and its enclosing window assignment. No
        # GPU statements run; Python retains the exact captured-name binding.
        function.args=ast.arguments(posonlyargs=[],args=[],kwonlyargs=[],kw_defaults=[],defaults=[])
        function.body=[reporter,assignment,ast.Expr(value=ast.Call(func=ast.Name(id='publish',ctx=ast.Load()),args=[],keywords=[]))]
        tree=ast.fix_missing_locations(ast.Module(body=[function],type_ignores=[]))
        scope=dict(total=32212,report={},began=0,output=Path('/tmp/not-executed'),
            setup=SimpleNamespace(parent=SimpleNamespace(time=SimpleNamespace(monotonic=lambda:1))),
            torch=SimpleNamespace(cuda=SimpleNamespace(max_memory_allocated=lambda:7)),
            base=SimpleNamespace(write=lambda path,report:writes.append((path,report.copy()))))
        exec(compile(tree,'actual ring reporter','exec'),scope);scope['operation']()
    with pytest.raises(AttributeError,match="'int' object has no attribute 'write'"):
        execute(candidate.parent.operation_source())
    assert not writes
    execute(candidate.operation_source())
    assert writes==[(Path('/tmp/not-executed/result.json'),dict(seconds=1,peak_GPU_allocated_bytes=7))]
