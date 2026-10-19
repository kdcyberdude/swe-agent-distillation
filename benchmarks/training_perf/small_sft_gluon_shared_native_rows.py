"""Keep native64 query rows with shared Q and native QK/PV warp layouts."""
import linecache
from types import ModuleType
try:
    from . import small_sft_gluon_shared_native_pv as parent
except ImportError:
    import small_sft_gluon_shared_native_pv as parent

original = parent.source()
edits = [
    ('block*32+gl.arange(0,32,', 'block*64+gl.arange(0,64,', 3),
    ('gl.bfloat16,(32,128)', 'gl.bfloat16,(64,128)', 1),
    ('gl.full((32,),', 'gl.full((64,),', 2),
    ('gl.full((32,128),', 'gl.full((64,128),', 4),
    ('(block+1)*32', '(block+1)*64', 1),
    ('gl.full((32,64),', 'gl.full((64,64),', 1),
    ('((length+31)//32,8)', '((length+63)//64,8)', 1),
]
changed = original
for before, after, count in edits:
    if changed.count(before)!=count:
        raise ValueError('Exact shared M32/native-PV source required')
    changed = changed.replace(before, after)
inverse = changed
for before, after, count in reversed(edits):
    assert inverse.count(after)==count
    inverse = inverse.replace(after, before)
assert inverse==original
name = __file__+':kernel'
linecache.cache[name] = (len(changed), None, changed.splitlines(True), name)
module = ModuleType('small_sft_gluon_shared_native_rows_kernel')
exec(compile(changed, name, 'exec'), module.__dict__)
kernel = module.kernel


def source(): return changed


def forward(torch, q, k, v):
    module.kernel = kernel
    return module.forward(torch, q, k, v)
