"""Native M64/N64 primal with eight shared Q64 and four PV128 fragments.

Keeping64 query rows avoids the M32 experiment's duplicated K/V loads per
query range. All512 QK features and PV outputs remain in one CTA. Compile
resources and actual operation cost must pass before numerical promotion.
"""
import linecache
from pathlib import Path
from types import ModuleType
try:
    from . import small_sft_gluon_query as parent
    from .small_sft_forward_resources import native
except ImportError:
    import small_sft_gluon_query as parent
    from small_sft_forward_resources import native

CONFIGS = {'native_shared_query':(64,64,8,512,False)}
original = Path(parent.__file__).read_text()
changed = original
edits = [
    ('gl.NVMMADistributedLayout([2,0],[2,4],[16,8])','gl.NVMMADistributedLayout([2,0],[4,2],[16,8])',5),
    ('gl.BlockedLayout([1,4],[4,8],[2,4],[1,0])','gl.BlockedLayout([1,4],[4,8],[4,2],[1,0])',3),
    ('block*32','block*64',3),
    ('gl.arange(0,32,','gl.arange(0,64,',3),
    ('(32,),','(64,),',2),
    ('gl.full((32,128),','gl.full((64,128),',4),
    ('gl.full((32,64),','gl.full((64,64),',1),
    ('(block+1)*32','(block+1)*64',1),
    ('((length+31)//32,8)','((length+63)//64,8)',1),
]
for before,after,count in edits:
    if changed.count(before)!=count:raise ValueError('Exact original explicit primal required: '+before)
    changed = changed.replace(before,after)
query_start = changed.index('def query_fragment(')
key_start = changed.index('def key_fragment(')
value_start = changed.index('def value_fragment(')
query = changed[query_start:key_start]
key = changed[key_start:value_start]
if query.count('gl.arange(0,128,')!=1 or key.count('gl.arange(0,128,')!=1:
    raise ValueError('Fixed128-feature source fragments required')
query = query.replace('gl.arange(0,128,','gl.arange(0,64,')
query = query.replace('return gl.convert_layout(value,gl.DotOperandLayout(0,mma,2))',
    'return gl.allocate_shared_memory(gl.bfloat16,(64,64),gl.SwizzledSharedLayout(8,1,8,[1,0]),value)')
key = key.replace('gl.arange(0,128,','gl.arange(0,64,')
changed = changed[:query_start]+query+key+changed[value_start:]
before = '\n'.join(f'    q{i} = query_fragment(Q,block,head,T,QS,QH,{128*i})' for i in range(4))
after = '\n'.join(f'    q{i} = query_fragment(Q,block,head,T,QS,QH,{64*i})' for i in range(8))
if changed.count(before)!=1:raise ValueError('Exact original query loading required')
changed = changed.replace(before,after,1)
before = '\n'.join(f'        score = mma_v2(q{i},key_fragment(K,start,head,T,KS,KH,{128*i}),score)' for i in range(4))
after = '\n'.join(f'        score = mma_v2(q{i}.load(gl.DotOperandLayout(0,mma,2)),key_fragment(K,start,head,T,KS,KH,{64*i}),score)' for i in range(8))
if changed.count(before)!=1:raise ValueError('Exact original QK products required')
changed = changed.replace(before,after,1)
name = __file__+':kernel'
linecache.cache[name] = (len(changed),None,changed.splitlines(True),name)
module = ModuleType('small_sft_gluon_native_query_kernel')
exec(compile(changed,name,'exec'),module.__dict__)
kernel = module.kernel


def source():return changed


def forward(torch,q,k,v,*,case='native_shared_query'):
    if case!='native_shared_query':raise ValueError('Explicit native-geometry shared-query case required')
    module.kernel = kernel
    return module.forward(torch,q,k,v)
