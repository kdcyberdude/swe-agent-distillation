"""Distribute the same full D512 attention tile across sixteen warps."""
import linecache
from types import ModuleType

import small_sft62_headsplit_ranked as original

text = original.text
edits = [
    ('gl.NVMMADistributedLayout([2,0], [2,4,1], [1,16,8])',
     'gl.NVMMADistributedLayout([2,0], [2,4,2], [1,16,8])', 5),
    ('gl.BlockedLayout([1,1,4], [1,4,8], [2,4,1], [2,1,0])',
     'gl.BlockedLayout([1,1,4], [1,4,8], [2,4,2], [2,1,0])', 2),
    ('gl.BlockedLayout([1,4,1], [1,8,4], [2,1,4], [1,2,0])',
     'gl.BlockedLayout([1,4,1], [1,8,4], [2,1,8], [1,2,0])', 1),
    ('num_warps=8,num_stages=1', 'num_warps=16,num_stages=1', 1)]
for before, after, count in edits:
    if text.count(before) != count:
        raise ValueError('Exact warp distribution seam required')
    text = text.replace(before, after)
inverse = text
for before, after, _ in reversed(edits):
    inverse = inverse.replace(after, before)
if inverse != original.text:
    raise ValueError('Warp distribution source inverse failed')
name = __file__+':kernel'
linecache.cache[name] = (len(text), None, text.splitlines(True), name)
module = ModuleType('headsplit_sixteen_warp_kernel')
exec(compile(text,name,'exec'),module.__dict__)
kernel = module.kernel


def forward(torch,q,k,v):
    module.kernel = kernel
    return module.forward(torch,q,k,v)
