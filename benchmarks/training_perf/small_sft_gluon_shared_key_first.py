"""Stage each K fragment before loading its Q operand; retain M64N64 math."""
import linecache
from types import ModuleType

try:
    from . import small_sft_gluon_shared_native_rows as parent
except ImportError:
    import small_sft_gluon_shared_native_rows as parent

original = parent.source()
edits = []
for index,offset in enumerate((0,128,256,384)):
    before = f'        score = mma_v2(q{index}.load(gl.DotOperandLayout(0,mma,2)),key_fragment(K,start,head,T,KS,KH,{offset}),score)'
    after = f'        key = key_fragment(K,start,head,T,KS,KH,{offset})\n        score = mma_v2(q{index}.load(gl.DotOperandLayout(0,mma,2)),key,score)'
    edits.append((before,after))
changed = original
for before,after in edits:
    assert changed.count(before)==1,before
    changed = changed.replace(before,after,1)
inverse = changed
for before,after in reversed(edits):inverse = inverse.replace(after,before,1)
assert inverse==original
name = __file__+':kernel'
linecache.cache[name] = (len(changed),None,changed.splitlines(True),name)
module = ModuleType('small_sft_gluon_shared_key_first_kernel')
exec(compile(changed,name,'exec'),module.__dict__)
kernel = module.kernel


def source():return changed


def forward(torch,q,k,v):
    module.kernel = kernel
    return module.forward(torch,q,k,v)
