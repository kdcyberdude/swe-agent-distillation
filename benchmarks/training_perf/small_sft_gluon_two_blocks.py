"""M32N32W4 shared-Q primal; retain full D512 without repeated QK."""
import linecache
from types import ModuleType

try:
    from . import small_sft_gluon_shared_native_pv as parent
except ImportError:
    import small_sft_gluon_shared_native_pv as parent

original = parent.source()
edits = [
    ('gl.NVMMADistributedLayout([2,0],[2,4],[16,8])','gl.NVMMADistributedLayout([2,0],[2,2],[16,8])',3),
    ('gl.NVMMADistributedLayout([2,0],[1,8],[16,8])','gl.NVMMADistributedLayout([2,0],[1,4],[16,8])',3),
    ('gl.BlockedLayout([1,4],[4,8],[2,4],[1,0])','gl.BlockedLayout([1,4],[4,8],[2,2],[1,0])',2),
    ('gl.BlockedLayout([1,4],[1,32],[8,1],[1,0])','gl.BlockedLayout([1,4],[1,32],[4,1],[1,0])',1),
    ('keys = start+gl.arange(0,64,layout=gl.SliceLayout(1,load))','keys = start+gl.arange(0,32,layout=gl.SliceLayout(1,load))',2),
    ('columns = gl.arange(0,64,layout=gl.SliceLayout(0,mma))','columns = gl.arange(0,32,layout=gl.SliceLayout(0,mma))',1),
    ('for start in range(0,gl.minimum(T,(block+1)*32),64):','for start in range(0,gl.minimum(T,(block+1)*32),32):',1),
    ('score = gl.full((32,64),0.,gl.float32,mma)','score = gl.full((32,32),0.,gl.float32,mma)',1),
    ('num_warps=8,num_stages=1','num_warps=4,num_stages=1',1),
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
module = ModuleType('small_sft_gluon_two_blocks_kernel')
exec(compile(changed,name,'exec'),module.__dict__)
kernel = module.kernel


def source():return changed


def forward(torch,q,k,v):
    module.kernel = kernel
    return module.forward(torch,q,k,v)
