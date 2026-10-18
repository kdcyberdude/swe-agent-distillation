"""Shared M32 query fragments with native QK2x4 and PV1x8 warp layouts."""
import linecache
from types import ModuleType

try:
    from . import small_sft_gluon_shared_query as parent
except ImportError:
    import small_sft_gluon_shared_query as parent

original = parent.source()
edits = []
for name, following in (('value_fragment', 'store_fragment'), ('store_fragment', 'kernel')):
    start = original.index('def '+name+'(')
    end = original.index('@gluon.jit\ndef '+following+'(', start)
    before = original[start:end]
    after = before.replace('gl.NVMMADistributedLayout([2,0],[2,4],[16,8])',
                           'gl.NVMMADistributedLayout([2,0],[1,8],[16,8])')
    if name=='value_fragment':
        after = after.replace('gl.BlockedLayout([1,4],[4,8],[2,4],[1,0])',
                              'gl.BlockedLayout([1,4],[1,32],[8,1],[1,0])')
    edits.append((before, after))
before = '    block = gl.program_id(0)\n'
edits.append((before, '    pv:gl.constexpr = gl.NVMMADistributedLayout([2,0],[1,8],[16,8])\n'+before))
edits += [(f'n{i} = gl.full((32,128),0.,gl.float32,mma)',
           f'n{i} = gl.full((32,128),0.,gl.float32,pv)') for i in range(4)]
edits.append(('p = gl.convert_layout(probability.to(gl.bfloat16),gl.DotOperandLayout(0,mma,2))',
              'p = gl.convert_layout(probability.to(gl.bfloat16),gl.DotOperandLayout(0,pv,2))\n        scale = gl.convert_layout(alpha,gl.SliceLayout(1,pv))'))
edits += [(f'n{i}*alpha[:,None]', f'n{i}*scale[:,None]') for i in range(4)]
edits.append(('    divisor = gl.where(rows<T,denominator,1.)\n',
              '    divisor = gl.where(rows<T,denominator,1.)\n    output_divisor = gl.convert_layout(divisor,gl.SliceLayout(1,pv))\n'))
edits += [(f'store_fragment(O,n{i},divisor,', f'store_fragment(O,n{i},output_divisor,') for i in range(4)]
changed = original
for before, after in edits:
    if changed.count(before)!=1:
        raise ValueError('Exact original shared M32 primal required')
    changed = changed.replace(before, after, 1)
inverse = changed
for before, after in reversed(edits):
    inverse = inverse.replace(after, before, 1)
if inverse!=original:
    raise ValueError('Shared-query native-PV source inverse failed')
name = __file__+':kernel'
linecache.cache[name] = (len(changed), None, changed.splitlines(True), name)
module = ModuleType('small_sft_gluon_shared_native_pv_kernel')
exec(compile(changed, name, 'exec'), module.__dict__)
kernel = module.kernel


def source():
    return changed


def forward(torch, q, k, v):
    module.kernel = kernel
    return module.forward(torch, q, k, v)
