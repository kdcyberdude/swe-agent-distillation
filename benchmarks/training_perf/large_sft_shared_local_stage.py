"""Local decoder prototype with per-layer shared host slots across documents.

Keep native QKV lookahead, local rings and compressed MLP arithmetic. Replace
slab-wide version guards with owner/generation/slot-version checks at every
payload or root read. Canonical decoder and rolling-reset proofs are required.
"""
import inspect
import textwrap
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_lossless_KV_stage as parent
    from . import large_sft_shared_token_cache as cache
    from . import large_sft_shared_token_slots as ownership
except ImportError:
    import large_sft_lossless_KV_stage as parent
    import large_sft_shared_token_cache as cache
    import large_sft_shared_token_slots as ownership

lookahead=parent.parent.lookahead
base_layer=lookahead.parent.LocalLayer
replace=lookahead.parent.stage.fast.local.attention.replace

SEAMS={
    'begin_backward':[
        ('super().begin_backward()','_base_layer.begin_backward(self)',1),
        ('self.host_version=self.values.host._version','self.values.freeze()',1),
    ],
    'previous_root':[
        ('assert self.host_version==self.values.host._version','self.values.check(start)',1),
        ('    length=min(1024,self.total-start);width=self.values.host_width\n'
         '    source=self.values.host.narrow(0,start*width,length*5376).view(1,length,5376)',
         '    source=self.values.root_source(start)',1),
        ('        root=source.to(self.values.device,non_blocking=True)',
         '        root=source.to(self.values.device,non_blocking=True)\n'
         '        self.values.root_read_enqueued(start)',1),
    ],
    'backward':[
        ('assert self.host_version==self.values.host._version','self.values.check(start)',1),
        ('result=super().backward(start,incoming,parameters)',
         'result=_base_layer.backward(self,start,incoming,parameters)',1),
    ],
}


def method_source(name):
    return replace(textwrap.dedent(inspect.getsource(getattr(lookahead.Layer,name))),SEAMS[name])


_scope={**vars(lookahead),'_base_layer':base_layer}
for _name in SEAMS:
    exec(compile(method_source(_name),__file__+':slot_guard_'+_name,'exec'),_scope)


def select_pool(torch,device,pools,index,GPU_MLP):
    fields=cache.values.ROOT if GPU_MLP else cache.values.FIELDS
    elements=1024*sum(width for _,width in fields)
    if index not in pools:
        raw=torch.empty(40*elements,dtype=torch.bfloat16,pin_memory=True)
        views=ownership.independent_views(torch,raw.untyped_storage(),elements,40)
        pools[index]=ownership.Slots(views,torch.cuda.Stream(device=device))
    pool=pools[index]
    assert pool.copy_stream.device==device and all(value.numel()==elements for value in pool.values)
    return pool


class LocalLayer(parent.LocalLayer):
    begin_backward=_scope['begin_backward']
    previous_root=_scope['previous_root']
    backward=_scope['backward']

    def __init__(self,*args,pools,document,GPU_MLP=False,verify_native_base=True):
        index=args[2]
        def shared_cache(torch,device,unused_stream,*,GPU_MLP=False):
            pool=select_pool(torch,device,pools,index,GPU_MLP)
            return cache.Cache(torch,device,pool.copy_stream,GPU_MLP=GPU_MLP,pool=pool,document=document)
        fields=SimpleNamespace(**{**vars(cache.values),'Cache':shared_cache})
        raw=FunctionType(parent._initialize.__code__,{**parent._initialize.__globals__,'values':fields},
            '__init__',parent._initialize.__defaults__,parent._initialize.__closure__)
        raw.__kwdefaults__=parent._initialize.__kwdefaults__
        initialize=FunctionType(parent._layer_init.__code__,{**parent._layer_init.__globals__,'_initialize':raw},
            '__init__',parent._layer_init.__defaults__,parent._layer_init.__closure__)
        initialize.__kwdefaults__=parent._layer_init.__kwdefaults__
        initialize(self,*args,GPU_MLP=GPU_MLP,verify_native_base=verify_native_base)
        # No transfer occurs during construction. Both document callbacks,
        # including extra-root lookahead, now use the same pool copy stream.
        self.stream=self.values.stream


class Stage(parent.Stage):
    def __init__(self,torch,policy,indices,native,total,position_embeddings,*,pools,document,
        GPU_MLP=(),verify_native_base=True):
        assert indices and sorted(set(indices))==list(indices) and all(index%6!=5 for index in indices)
        assert set(GPU_MLP)<=set(indices)
        self.torch,self.policy,self.native=torch,policy,native
        self.layers=[LocalLayer(torch,policy,index,native,total,position_embeddings[False],
            pools=pools,document=document,GPU_MLP=index in GPU_MLP,verify_native_base=verify_native_base)
            for index in indices]
        self.rows=[tuple(p for p in layer.module.parameters() if p.requires_grad) for layer in self.layers]

    def recycle(self,total,positions,document):
        assert all(layer.values.closed and not layer.values.leases for layer in self.layers)
        self.reset(total,positions)
        for layer in self.layers:
            assert not layer.values.leases
            layer.values.document=document

    def finish(self):
        report=super().finish()
        for layer in self.layers:
            assert layer.values.root_reads==31 and not layer.values.leases
        return {**report,'host_mutation_guard':'document/generation/committed-slot-version'}
