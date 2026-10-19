"""The same explicit-layout primal with four owned shared query fragments."""
import linecache
from pathlib import Path
from types import ModuleType
try:
    from . import small_sft_gluon_query as parent
    from .small_sft_forward_resources import native
except ImportError:
    import small_sft_gluon_query as parent
    from small_sft_forward_resources import native

CONFIGS = {'shared_query':(32,64,8,512,False)}
original = Path(parent.__file__).read_text()
changed = original
EDITS = [('return gl.convert_layout(value,gl.DotOperandLayout(0,mma,2))',
          'return gl.allocate_shared_memory(gl.bfloat16,(32,128),gl.SwizzledSharedLayout(8,1,8,[1,0]),value)')]
EDITS += [(f'mma_v2(q{i},key_fragment',f'mma_v2(q{i}.load(gl.DotOperandLayout(0,mma,2)),key_fragment') for i in range(4)]
for before,after in EDITS:
    if changed.count(before)!=1:
        raise ValueError('Exact original explicit-layout primal required')
    changed = changed.replace(before,after,1)
restored = changed
for before,after in reversed(EDITS):restored = restored.replace(after,before,1)
if restored!=original:raise ValueError('Shared-query source inverse failed')
name = __file__+':kernel'
linecache.cache[name] = (len(changed),None,changed.splitlines(True),name)
module = ModuleType('small_sft_gluon_shared_query_kernel')
exec(compile(changed,name,'exec'),module.__dict__)
kernel = module.kernel


def source():return changed


def forward(torch,q,k,v,*,case='shared_query'):
    if case!='shared_query':raise ValueError('Explicit shared-query case required')
    module.kernel = kernel
    return module.forward(torch,q,k,v)
