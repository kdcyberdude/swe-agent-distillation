"""Four D1536 rows per CTA with an explicit, separate warp for each row."""
from functools import lru_cache
import linecache
from pathlib import Path
from types import ModuleType

import small_sft_rmsnorm as current

PROTOTYPE = Path(__file__).with_name('research')/'small_sft50_row_rmsnorm.py'


def prototype():
    module = ModuleType('original_four_row_rms')
    module.__file__ = str(PROTOTYPE)
    exec(compile(PROTOTYPE.read_text(),str(PROTOTYPE),'exec'),module.__dict__)
    return module


def kernel_source():
    original = prototype().KERNELS
    changed = original.replace('@triton.jit','@gluon.jit').replace('tl.','gl.')
    edits = [
        ('    row=gl.program_id(0)*ROWS+gl.arange(0,ROWS)',
         '    layout:gl.constexpr=gl.BlockedLayout([1,4],[1,32],[4,1],[1,0])\n'
         '    row=gl.program_id(0)*ROWS+gl.arange(0,ROWS,layout=gl.SliceLayout(1,layout))'),
        ('    col=gl.arange(0,BLOCK)',
         '    col=gl.arange(0,BLOCK,layout=gl.SliceLayout(0,layout))'),
    ]
    for before,after in edits:
        assert changed.count(before)==2,before
        changed = changed.replace(before,after)
    inverse = changed
    for before,after in reversed(edits):inverse = inverse.replace(after,before)
    assert inverse.replace('gl.','tl.').replace('@gluon.jit','@triton.jit')==original
    return changed


@lru_cache(maxsize=1)
def kernels():
    import triton
    from triton.experimental import gluon
    from triton.experimental.gluon import language as gl
    from triton.experimental.gluon.language.extra import libdevice
    source = kernel_source()
    name = __file__+':kernels'
    linecache.cache[name] = (len(source),None,source.splitlines(True),name)
    module = ModuleType('D1536_warp_rows_kernels')
    module.__file__ = name
    module.__dict__.update(triton=triton,gluon=gluon,gl=gl,libdevice=libdevice)
    exec(compile(source,name,'exec'),module.__dict__)
    return module.forward,module.backward


def row_module():
    source = PROTOTYPE.read_text()
    before,after = 'num_warps=4 if dim<=512 else 8','num_warps=4'
    assert source.count(before)==2
    changed = source.replace(before,after)
    assert changed.replace(after,before)==source
    module = ModuleType('D1536_warp_rows_autograd')
    module.__file__ = __file__
    exec(compile(changed,__file__+':autograd','exec'),module.__dict__)
    module.kernels = kernels
    return module


def create(torch, *, enabled=False):
    if enabled is not True:
        raise ValueError('Explicit D1536 warp-row experiment required')
    baseline = current.create(torch,enabled=True)
    row_norm = row_module().create(torch,enabled=True)
    def norm(inputs,weight,eps):
        return (row_norm if inputs.shape[-1]==1536 else baseline)(inputs,weight,eps)
    return norm
