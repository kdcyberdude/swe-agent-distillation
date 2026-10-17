"""D512 BF16/F32 forward screens for launch order and accumulator storage.

Output splitting repeats QK computation; that work receives no useful-FLOP
credit. The unchanged per-row equations still require actual numerical gates.
"""
from functools import lru_cache
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONFIGS = {'lpt': (64, 64, 8, 512, True),
           'split256-m32w4': (32, 64, 4, 256, False),
           'split256-m32w8': (32, 64, 8, 256, False),
           'split256-m64w8': (64, 64, 8, 256, False),
           'split128-m64w4': (64, 64, 4, 128, False)}
EDITS = [
    ('M:tl.constexpr,N:tl.constexpr,R:tl.constexpr):',
     'M:tl.constexpr,N:tl.constexpr,R:tl.constexpr,W:tl.constexpr,ORDER:tl.constexpr):'),
    ('    block=tl.program_id(0);head=tl.program_id(1)',
     '''    if ORDER:
        linear=tl.program_id(0)
        block=tl.cdiv(T,M)-1-linear//8
        head=linear%8
    else:
        block=tl.program_id(0);head=tl.program_id(1)
    output_part=tl.program_id(2)'''),
    ('all_features=tl.arange(0,512)', 'all_features=output_part*W+tl.arange(0,W)'),
    ('numerator=tl.zeros((M,512),tl.float32)', 'numerator=tl.zeros((M,W),tl.float32)'),
    ('    tl.store(LSE+head*T+rows,maximum*0.6931471805599453+tl.log(divisor),rows<T)',
     '    if output_part==0:\n        tl.store(LSE+head*T+rows,maximum*0.6931471805599453+tl.log(divisor),rows<T)'),
]


def native():
    path = HERE / 'research/small_sft50_bf16_stream_forward.py'
    spec = importlib.util.spec_from_file_location('forward_resources_native', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def source():
    original = native().SOURCE
    changed = original
    for before, after in EDITS:
        if changed.count(before) != 1:
            raise ValueError('Exact qualified BF16/F32 forward source required')
        changed = changed.replace(before, after, 1)
    inverse = changed
    for before, after in reversed(EDITS):
        inverse = inverse.replace(after, before, 1)
    if inverse != original:
        raise ValueError('Forward resource source inverse failed')
    return changed


@lru_cache(maxsize=1)
def kernel():
    import linecache
    from types import ModuleType
    import triton
    import triton.language as tl
    text = source()
    name = __file__ + ':kernel'
    linecache.cache[name] = (len(text), None, text.splitlines(True), name)
    module = ModuleType('forward_resources_kernel')
    module.__dict__.update(triton=triton, tl=tl)
    exec(compile(text, name, 'exec'), module.__dict__)
    return module.forward


def forward(torch, query, key, value, *, case):
    if case not in CONFIGS:
        raise ValueError('Explicit bounded forward-resource case required')
    if (query.ndim != 4 or query.shape[0] != 1 or query.shape[2:] != (8, 512)
            or key.shape != query.shape or value.shape != query.shape
            or not 0 < query.shape[1] <= 32768
            or any(t.dtype != torch.bfloat16 or t.device != query.device
                   or t.stride(-1) != 1 for t in (query, key, value))):
        raise ValueError('Fixed BF16 BSHD8 D512 contract required')
    rows, columns, warps, width, order = CONFIGS[case]
    length = query.shape[1]
    blocks = (length + rows - 1) // rows
    grid = (blocks * 8, 1, 512 // width) if order else (blocks, 8, 512 // width)
    output = torch.empty((1, length, 8, 512), device=query.device, dtype=torch.bfloat16)
    lse = torch.empty((1, 8, length), device=query.device, dtype=torch.float32)
    launch = kernel()[grid](query, key, value, output, lse, length,
        *query.stride()[1:3], *key.stride()[1:3], *value.stride()[1:3],
        rows, columns, 64, width, order,
        num_warps=warps, num_stages=1, enable_fp_fusion=False)
    return output, lse, launch
