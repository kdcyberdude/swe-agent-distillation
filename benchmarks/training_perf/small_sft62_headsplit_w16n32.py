"""Sixteen-warps with shared Q and32-key tiles to fit the128-register budget."""
import linecache
from types import ModuleType

import small_sft62_headsplit_shared as original

text = original.text
edits = [
    ('gl.NVMMADistributedLayout([2,0], [2,4,1], [1,16,8])',
     'gl.NVMMADistributedLayout([2,0], [2,4,2], [1,16,8])',5),
    ('gl.BlockedLayout([1,1,4], [1,4,8], [2,4,1], [2,1,0])',
     'gl.BlockedLayout([1,1,4], [1,4,8], [2,4,2], [2,1,0])',2),
    ('gl.BlockedLayout([1,4,1], [1,8,4], [2,1,4], [1,2,0])',
     'gl.BlockedLayout([1,4,1], [1,8,4], [2,1,8], [1,2,0])',1),
    ('keys = start+gl.arange(0,64,','keys = start+gl.arange(0,32,',2),
    ('columns = gl.arange(0,64,','columns = gl.arange(0,32,',1),
    ('range(0,gl.minimum(T,(block+1)*64),64)',
     'range(0,gl.minimum(T,(block+1)*64),32)',1),
    ('gl.full((2,64,64),','gl.full((2,64,32),',2),
    ('num_warps=8,num_stages=1','num_warps=16,num_stages=1',1)]
for before,after,count in edits:
    if text.count(before) != count:
        raise ValueError('Exact key-tile/warp geometry seam required')
    text = text.replace(before,after)
# The eight existing(2,64,32)output initializers intentionally stay unchanged.
# Only the partial-score and probability-broadcast tensors change their key axis.
name = __file__+':kernel'
linecache.cache[name] = (len(text),None,text.splitlines(True),name)
module = ModuleType('headsplit_shared_query_sixteen_warp_key32_kernel')
exec(compile(text,name,'exec'),module.__dict__)
kernel = module.kernel


def forward(torch,q,k,v):
    module.kernel = kernel
    return module.forward(torch,q,k,v)
