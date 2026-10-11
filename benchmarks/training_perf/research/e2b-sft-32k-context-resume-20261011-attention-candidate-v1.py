"""Default-off E2B exact32768 tiled operation candidate; arithmetic qualification held."""
import ast
import hashlib
import importlib.util
from pathlib import Path
from types import ModuleType

HERE = Path(__file__).resolve().parent
PROVIDER = HERE / 'sft31-current-attention-fused-pack-training-resume-20261010-candidate-v1.py'
PIN = '2812a8e5cba38798340a271f59c6a35d1850974815fb970515067ac6c1a5060c'


def provider():
    raw = PROVIDER.read_bytes()
    if len(raw) > 32768 or hashlib.sha256(raw).hexdigest() != PIN:
        raise ValueError('Frozen original fused-pack provider changed')
    spec = importlib.util.spec_from_file_location('private_e2b32k_provider', PROVIDER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def core_seams():
    return [
        ('    rows = [(start, min(start+1024,length), 0 if window is None else max(0,start-window+1))\n        for start in range(0,length,1024)]',
         '    chunk = 256 if window is None else 1024\n    rows = [(start, min(start+chunk,length), 0 if window is None else max(0,start-window+1))\n        for start in range(0,length,chunk)]'),
        ('q.shape[1] != 32 or not 1225 <= q.shape[2] <= 1952', 'q.shape[1] != 8 or q.shape[2] != 32768'),
        ('Original B1/Q32/current batch-length range only', 'Exact E2B B1/Q8/T32768 operation only'),
        ('(16,2) if window == 1024 and dim == 256 else (4,8)', '(1,8) if window == 512 and dim == 256 else (1,8)'),
        ('Exact localD256/window1024 or globalD512/causal-only geometry', 'Exact E2B localD256/window512 or globalD512/causal geometry'),
        ('go.shape != (1,length,32,dim)', 'go.shape != (1,length,8,dim)'),
        ('y = torch.empty((1,total,32,dim)', 'y = torch.empty((1,total,8,dim)'),
        ('for head in range(0,32,groups):', 'for head in range(0,8,groups):'),
        ('for head in reversed(range(0,32,groups)):', 'for head in reversed(range(0,8,groups)):'),
    ]


def pointwise_seams():
    return [
        ('not 1225 <= total <= 1952', 'total != 32768'),
        ('query_start not in (0, 1024)', 'type(query_start) is not int or not 0 <= query_start < total or query_start % (256 if window is None else 1024) != 0'),
        ('(groups, window) not in ((2, 1024), (8, None))', '(groups, window) not in ((8, 512), (8, None))'),
        ('end = min(query_start + 1024, total)', 'end = min(query_start + (256 if window is None else 1024), total)'),
    ]


def transform(source, seams, inverse=False):
    for before, after in reversed(seams) if inverse else seams:
        old, new = (after, before) if inverse else (before, after)
        if source.count(old) != 1:
            raise ValueError('Exactly one E2B geometry seam required: ' + old)
        source = source.replace(old, new, 1)
    return source


def sources(original):
    old_core = original.render()
    raw = PROVIDER.read_text()
    old_pointwise = ast.get_source_segment(raw, next(n for n in ast.parse(raw).body
        if isinstance(n, ast.FunctionDef) and n.name == '_pointwise'))
    result = []
    for source, seams in ((old_core,core_seams()), (old_pointwise,pointwise_seams())):
        rendered = transform(source,seams)
        if transform(rendered,seams,inverse=True) != source:
            raise ValueError('Whole-source inverse failed')
        ast.parse(rendered)
        result.append(rendered)
    return tuple(result)


def create(torch, *, enabled=False):
    if not enabled:
        raise RuntimeError('E2B32K operation requires explicit root admission')
    original = provider()
    core_source, pointwise_source = sources(original)
    scope = {}
    exec(compile(pointwise_source, __file__ + ':geometry', 'exec'), scope)
    module = ModuleType('private_e2b32k_fused_pack_core')
    module.__dict__['_fused_pack'] = scope['_pointwise'](torch, original._bind_kernel())
    exec(compile(core_source, __file__ + ':core', 'exec'), module.__dict__)
    return original._load('fill').create(torch, module.create(torch, enabled=True), enabled=True)


if __name__ == '__main__':
    print('{"default_off":true,"GPU_calls":0,"T":32768,"training_bound":false,"arithmetic_qualified":false}')
