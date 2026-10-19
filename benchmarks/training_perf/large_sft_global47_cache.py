"""Fixed layer46-to47 lossless activation-cache placement experiment.

Keep the existing root, copy-stream, static-KV and decoder implementations.
Only global layer47 may use the already qualified integer MLP codec. Actual
global-cache roots, gradients and allocation peaks still require qualification.
"""
from contextlib import contextmanager
import inspect
import textwrap
from types import FunctionType

try:
    from . import large_sft_root_anchor_copy_stream_cache as parent
except ImportError:
    import large_sft_root_anchor_copy_stream_cache as parent

roots=parent.parent.parent.parent
mixed=roots.mixed
static=mixed.global_stage
BEFORE=(42,43,44,45,46)
AFTER=(42,43,44,45,47)


def replace(source,seams):
    changed=source
    for before,after in seams:
        assert changed.count(before)==1,before
        changed=changed.replace(before,after,1)
    inverse=changed
    for before,after in reversed(seams):inverse=inverse.replace(after,before,1)
    assert inverse==source
    return changed


def global_source():
    return replace(textwrap.dedent(inspect.getsource(static.parent.GlobalLayer.__init__)),[
        ('    assert not GPU_MLP\n    index=args[2]',
         '    index=args[2]\n    assert not GPU_MLP or index==47'),
        ('        assert not GPU_MLP','        assert not GPU_MLP or index==47'),
        ('local.select_pool(torch,device,pools,index,False)',
         'local.select_pool(torch,device,pools,index,GPU_MLP)'),
        ('pool=pool,document=document)','pool=pool,document=document,GPU_MLP=GPU_MLP)'),
        ('initialize(self,*args,GPU_MLP=False)','initialize(self,*args,GPU_MLP=GPU_MLP)'),
    ])


def stage_source():
    return replace(textwrap.dedent(inspect.getsource(mixed.Stage.__init__)),[
        ('all(index%6!=5 for index in GPU_MLP)',
         'all(index%6!=5 or index==47 for index in GPU_MLP)'),
        ('pools=pools,KV_pools=KV_pools,mapping=mapping,document=document)',
         'pools=pools,KV_pools=KV_pools,mapping=mapping,document=document,GPU_MLP=index in GPU_MLP)'),
    ])


def swap(indices):
    assert len(set(indices))==len(indices) and 46 in indices and 47 not in indices
    assert tuple(sorted(set(indices)&set(range(41,48))))==BEFORE
    return tuple(sorted((set(indices)-{46})|{47}))


@contextmanager
def binding(*,debug=True):
    assert not roots.BOUND
    original_stage=mixed.Stage.__init__;original_global=static._initialize
    stage_scope=dict(original_stage.__globals__)
    global_scope={**original_global.__globals__,'attention':static.attention}
    exec(compile(stage_source(),__file__+':fixed_global47_stage','exec'),stage_scope)
    exec(compile(global_source(),__file__+':global47_integer_cache','exec'),global_scope)
    function=stage_scope['__init__']
    # The root binding patches mixed.host_pool after this constructor is built.
    # Retain that module namespace rather than freezing the pre-binding pool.
    stage_init=FunctionType(function.__code__,original_stage.__globals__,function.__name__,
        function.__defaults__,function.__closure__)
    stage_init.__kwdefaults__=function.__kwdefaults__
    global_init=global_scope['__init__']
    mixed.Stage.__init__=stage_init;static._initialize=global_init
    proof={}
    try:
        with parent.binding(debug=debug) as proof:
            proof['global_MLP_cache_allowlist']=[47]
            proof['global47_source_binding_restored']=False
            yield proof
    finally:
        assert mixed.Stage.__init__ is stage_init and static._initialize is global_init
        mixed.Stage.__init__=original_stage;static._initialize=original_global
        proof['global47_source_binding_restored']=True
