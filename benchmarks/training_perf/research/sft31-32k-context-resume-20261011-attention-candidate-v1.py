"""Default-off actual32768 attention fit candidate; no graph or training binding."""
import ast
import hashlib
import importlib.util
from pathlib import Path
from types import ModuleType

HERE = Path(__file__).resolve().parent
PROVIDER = HERE / 'sft31-current-attention-fused-pack-training-resume-20261010-candidate-v1.py'
PIN = '2812a8e5cba38798340a271f59c6a35d1850974815fb970515067ac6c1a5060c'


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError('Exact 32K seam: ' + old)
    return source.replace(old, new, 1)


def provider():
    raw = PROVIDER.read_bytes()
    if hashlib.sha256(raw).hexdigest() != PIN:
        raise ValueError('Frozen current fused-pack arithmetic provider')
    spec = importlib.util.spec_from_file_location('private_32k_current_attention', PROVIDER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sources(original):
    core = original.render()
    old = '    rows = [(start, min(start+1024,length), 0 if window is None else max(0,start-window+1))\n        for start in range(0,length,1024)]'
    new = '    chunk = 256 if window is None else 1024\n    rows = [(start, min(start+chunk,length), 0 if window is None else max(0,start-window+1))\n        for start in range(0,length,chunk)]'
    core = replace_once(core, old, new)
    core = replace_once(core, 'not 1225 <= q.shape[2] <= 1952', 'q.shape[2] != 32768')
    source = PROVIDER.read_text()
    pointwise = ast.get_source_segment(source, next(n for n in ast.parse(source).body
        if isinstance(n, ast.FunctionDef) and n.name == '_pointwise'))
    pointwise = replace_once(pointwise, 'not 1225 <= total <= 1952', 'total != 32768')
    pointwise = replace_once(pointwise, 'query_start not in (0, 1024)',
        'type(query_start) is not int or not 0 <= query_start < total or query_start % (256 if window is None else 1024) != 0')
    pointwise = replace_once(pointwise, 'end = min(query_start + 1024, total)',
        'end = min(query_start + (256 if window is None else 1024), total)')
    ast.parse(core); ast.parse(pointwise)
    return core, pointwise


def create(torch, *, enabled=False):
    if not enabled:
        raise RuntimeError('32K fit operation requires explicit enablement')
    original = provider()
    core_source, pointwise_source = sources(original)
    scope = {}; exec(compile(pointwise_source, __file__ + ':32k_geometry', 'exec'), scope)
    module = ModuleType('private_32k_fused_pack_core')
    module.__dict__['_fused_pack'] = scope['_pointwise'](torch, original._bind_kernel())
    exec(compile(core_source, __file__ + ':32k_core', 'exec'), module.__dict__)
    core = module.create(torch, enabled=True)
    return original._load('fill').create(torch, core, enabled=True)


if __name__ == '__main__':
    print('{"default_off":true,"GPU_calls":0,"T":32768,"training_bound":false}')
