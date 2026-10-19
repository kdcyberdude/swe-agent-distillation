"""FP16 inter-block numerator storage; both useful dot products remain BF16/F32.

Separate precision hypothesis requiring original full-input numerical gates.
Softmax scores, maximum, denominator, dot accumulation and normalization use
FP32. Only the loop-carried numerator is rounded after each key block.
"""
from functools import lru_cache
import linecache
from types import FunctionType, ModuleType, SimpleNamespace

try:
    from . import small_sft_forward_width as width
except ImportError:
    import small_sft_forward_width as width

CONFIGS = {'state16_m64_w8': (64, 64, 8), 'state16_m32_w8': (32, 64, 8)}
EDITS = [
    ('numerator=tl.zeros((M,512),tl.float32)', 'numerator=tl.zeros((M,512),tl.float16)'),
    ('numerator=tl.dot(probability.to(tl.bfloat16),value,numerator*alpha[:,None])',
     'numerator=tl.dot(probability.to(tl.bfloat16),value,numerator.to(tl.float32)*alpha[:,None]).to(tl.float16)'),
    ('(numerator/divisor[:,None]).to(tl.bfloat16)',
     '(numerator.to(tl.float32)/divisor[:,None]).to(tl.bfloat16)'),
]
native = width.native


def source():
    original = native().SOURCE
    changed = original
    for before, after in EDITS:
        if changed.count(before) != 1:
            raise ValueError('Exact selected BF16/F32 primal required')
        changed = changed.replace(before, after, 1)
    inverse = changed
    for before, after in reversed(EDITS):
        inverse = inverse.replace(after, before, 1)
    if inverse != original:
        raise ValueError('Numerator-state source inverse failed')
    return changed


@lru_cache(maxsize=1)
def kernel():
    import triton
    import triton.language as tl
    text = source()
    name = __file__+':kernel'
    linecache.cache[name] = (len(text), None, text.splitlines(True), name)
    module = ModuleType('forward_numerator_state')
    module.__dict__.update(triton=triton, tl=tl)
    exec(compile(text, name, 'exec'), module.__dict__)
    return module.forward


forward = FunctionType(width.forward.__code__,
    {**vars(width), 'CONFIGS': CONFIGS, 'native': lambda: SimpleNamespace(kernel=kernel)})
