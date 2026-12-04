"""Same two-group arithmetic, with all queries in one64KiB shared store."""
import linecache
from types import ModuleType

import small_sft62_headsplit_ranked as original

text = original.text
edits = []
for index in range(4):
    edits += [
        (f'q{index} = query_fragment(Q,block,head,T,QS,QH,{index*32},False)',
         f'q{index} = query_fragment(Q,block,head,T,QS,QH,{index*32},True)'),
        (f'mma_v2(q{index},key_fragment',
         f'mma_v2(q{index}.load(gl.DotOperandLayout(0,mma,2)),key_fragment')]
for before, after in edits:
    if text.count(before) != 1:
        raise ValueError('Exact mixed-query storage seam required')
    text = text.replace(before, after, 1)
inverse = text
for before, after in reversed(edits):
    inverse = inverse.replace(after, before, 1)
if inverse != original.text:
    raise ValueError('Query storage source inverse failed')
name = __file__+':kernel'
linecache.cache[name] = (len(text), None, text.splitlines(True), name)
module = ModuleType('headsplit_shared_query_kernel')
exec(compile(text,name,'exec'),module.__dict__)
kernel = module.kernel


def forward(torch,q,k,v):
    module.kernel = kernel
    return module.forward(torch,q,k,v)
