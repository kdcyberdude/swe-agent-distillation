"""Default-off variable segment geometry for the retained native 32K arithmetic."""
import ast
import importlib.util
from pathlib import Path
from types import ModuleType

HERE = Path(__file__).resolve().parent
LENGTHS = range(2, 32769)


def sources():
    path = HERE / 'grpo-fullcycle-root-default-20261011-local-KV-retirement-v1.py'
    spec = importlib.util.spec_from_file_location('baseline_grpo_variable_native_attention', path)
    original = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    core, pointwise, provider = original.sources()
    old_core, old_pointwise = core, pointwise
    before, after = 'q.shape[2] != 32768', 'q.shape[2] not in range(2, 32769)'
    assert core.count(before) == 1
    core = core.replace(before, after, 1)
    before_point, after_point = 'total != 32768', 'total not in range(2, 32769)'
    assert pointwise.count(before_point) == 1
    pointwise = pointwise.replace(before_point, after_point, 1)
    assert core.replace(after, before, 1) == old_core
    assert pointwise.replace(after_point, before_point, 1) == old_pointwise
    ast.parse(core)
    ast.parse(pointwise)
    return core, pointwise, provider


def create(torch, *, enabled=False):
    if not enabled:
        raise ValueError('Root-admitted variable segment attention required')
    core, pointwise, provider = sources()
    namespace = {}
    exec(compile(pointwise, __file__ + ':geometry', 'exec'), namespace)
    module = ModuleType('baseline_grpo_variable_native_attention')
    module.__dict__['_fused_pack'] = namespace['_pointwise'](torch, provider._bind_kernel())
    exec(compile(core, __file__ + ':core', 'exec'), module.__dict__)
    return provider._load('fill').create(torch, module.create(torch, enabled=True), enabled=True)


if __name__ == '__main__':
    sources()
    for length in (2, 4, 255, 256, 257, 1023, 1024, 1025, 32140, 32768):
        for window, chunk in ((None, 256), (1024, 1024)):
            rows = [(start, min(start + chunk, length),
                     0 if window is None else max(0, start - window + 1))
                    for start in range(0, length, chunk)]
            assert rows[0][0] == 0 and rows[-1][1] == length
            assert all(a[1] == b[0] for a, b in zip(rows, rows[1:]))
            assert all(0 <= key <= start < end <= length for start, end, key in rows)
    print('{"default_off":true,"source_inverse_checked":true,"geometry_checked":true,"GPU_calls":0,"numerical_qualified":false}')
