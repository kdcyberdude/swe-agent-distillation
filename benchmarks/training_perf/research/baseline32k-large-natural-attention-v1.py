"""Admit the retained natural long lengths to the existing 32K tiled arithmetic."""
import ast
import importlib.util
from pathlib import Path
from types import ModuleType

HERE = Path(__file__).resolve().parent
LENGTHS = (32078, 32101, 32140, 32142, 32157, 32212, 32768)


def sources():
    path = HERE / 'grpo-fullcycle-root-default-20261011-local-KV-retirement-v1.py'
    spec = importlib.util.spec_from_file_location('baseline_natural_base', path)
    original = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    core, pointwise, provider = original.sources()
    old_core, old_pointwise = core, pointwise
    before, after = 'q.shape[2] != 32768', f'q.shape[2] not in {LENGTHS!r}'
    assert core.count(before) == 1
    core = core.replace(before, after, 1)
    before_point, after_point = 'total != 32768', f'total not in {LENGTHS!r}'
    assert pointwise.count(before_point) == 1
    pointwise = pointwise.replace(before_point, after_point, 1)
    assert core.replace(after, before, 1) == old_core
    assert pointwise.replace(after_point, before_point, 1) == old_pointwise
    ast.parse(core)
    ast.parse(pointwise)
    return core, pointwise, provider


def create(torch, *, enabled=False):
    if not enabled:
        raise ValueError('Explicit natural-length admission required')
    core, pointwise, provider = sources()
    namespace = {}
    exec(compile(pointwise, __file__ + ':geometry', 'exec'), namespace)
    module = ModuleType('baseline_natural_long_attention')
    module.__dict__['_fused_pack'] = namespace['_pointwise'](torch, provider._bind_kernel())
    exec(compile(core, __file__ + ':core', 'exec'), module.__dict__)
    return provider._load('fill').create(torch, module.create(torch, enabled=True), enabled=True)


if __name__ == '__main__':
    sources()
    # The existing min(end,T) handles each final partial query tile. Every
    # query has one writer; the causal local overlap remains window-1 keys.
    for length in LENGTHS:
        for window, chunk in ((None,256),(1024,1024)):
            rows = [(start,min(start+chunk,length),0 if window is None else max(0,start-window+1)) for start in range(0,length,chunk)]
            assert rows[0][0] == 0 and rows[-1][1] == length
            assert all(a[1] == b[0] for a,b in zip(rows,rows[1:]))
            assert all(0 <= kstart <= start < end <= length for start,end,kstart in rows)
    print('{"geometry_checks_passed":true,"arithmetic_body_changed":false,"GPU_calls":0,"numerical_qualified":false}')
