"""Shared M64 queries, N32 key tiles and QK4x2/PV1x8 warp layouts."""
import linecache
from types import ModuleType

try:
    from . import small_sft_gluon_shared_native_rows as parent
except ImportError:
    import small_sft_gluon_shared_native_rows as parent

original = parent.source()
edits = [
    ('gl.NVMMADistributedLayout([2,0],[2,4],[16,8])',
     'gl.NVMMADistributedLayout([2,0],[4,2],[16,8])',3),
    ('keys = start+gl.arange(0,64,layout=gl.SliceLayout(1,load))',
     'keys = start+gl.arange(0,32,layout=gl.SliceLayout(1,load))',2),
    ('columns = gl.arange(0,64,layout=gl.SliceLayout(0,mma))',
     'columns = gl.arange(0,32,layout=gl.SliceLayout(0,mma))',1),
    ('for start in range(0,gl.minimum(T,(block+1)*64),64):',
     'for start in range(0,gl.minimum(T,(block+1)*64),32):',1),
    ('score = gl.full((64,64),0.,gl.float32,mma)',
     'score = gl.full((64,32),0.,gl.float32,mma)',1),
]
changed = original
for before,after,count in edits:
    assert changed.count(before)==count,before
    changed = changed.replace(before,after)
inverse = changed
for before,after,count in reversed(edits):
    assert inverse.count(after)==count,after
    inverse = inverse.replace(after,before)
assert inverse==original
name = __file__+':kernel'
linecache.cache[name] = (len(changed),None,changed.splitlines(True),name)
module = ModuleType('small_sft_gluon_shared_n32_kernel')
exec(compile(changed,name,'exec'),module.__dict__)
kernel = module.kernel


def source():return changed


def forward(torch,q,k,v):
    module.kernel = kernel
    return module.forward(torch,q,k,v)
