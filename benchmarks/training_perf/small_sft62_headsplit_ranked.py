"""Typed batched MMA layout and the installed Gluon broadcast API."""
import linecache
from types import ModuleType

import small_sft62_headsplit_return as original

old = 'gl.NVMMADistributedLayout([2,0], [2,4,1], [16,8])'
new = 'gl.NVMMADistributedLayout([2,0], [2,4,1], [1,16,8])'
if original.text.count(old) != 5:
    raise ValueError('All five three-dimensional MMA layouts required')
text = original.text.replace(old,new)
before = 'gl.broadcast_to(probability.to(gl.bfloat16)[None,:,:],(2,64,64))'
after = 'gl.broadcast(probability.to(gl.bfloat16)[None,:,:],gl.full((2,64,64),0,gl.bfloat16,mma))[0]'
if text.count(before) != 1:
    raise ValueError('Exact full-probability warp-group broadcast required')
text = text.replace(before,after,1)
if text.replace(after,before,1).replace(new,old) != original.text:
    raise ValueError('Batched layout/API source inverse failed')
name = __file__+':kernel'
linecache.cache[name] = (len(text),None,text.splitlines(True),name)
module = ModuleType('headsplit_ranked_broadcast_kernel')
exec(compile(text,name,'exec'),module.__dict__)
kernel = module.kernel


def forward(torch,q,k,v):
    module.kernel = kernel
    return module.forward(torch,q,k,v)
