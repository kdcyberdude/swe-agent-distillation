"""Static-stage token layers with explicit GPU MLP cache placement.

Use the same cached native decoder formulas as the operation-gated stage.
Select storage before allocating pinned memory; replacing a full host cache
after allocation would retain the old pinned allocator slabs.
"""
import inspect
try:
    from . import large_sft_token_stage as stage
except ImportError:
    import large_sft_token_stage as stage


def layer_class(global_attention):
    fast=stage.fast
    source=fast.local.attention.replace(fast.constructor_source(global_attention),[
        ('native,total,position_embeddings):','native,total,position_embeddings,*,GPU_MLP=False):',1),
        ('self.values=values.Cache(torch,device,self.stream)',
         'self.values=values.Cache(torch,device,self.stream,GPU_MLP=GPU_MLP)',1),
    ])
    namespace={**vars(fast.local),'_global_provider':fast.global_layer.provider}
    exec(compile(source,__file__+':static_cache_placement','exec'),namespace)
    parent=fast.GlobalLayer if global_attention else fast.LocalLayer
    # Standalone decoder proofs run a full native control first. A model
    # pipeline has no such control, so its independent control store is empty.
    finish=fast.local.attention.replace(inspect.getsource(fast.finish),[
        ('        for state in self.statistics:state.finish()',
         '        for state in self.statistics:\n'
         '            if state.stored:state.finish()\n'
         '            else:assert state.consumed==state.bytes==0 and not state.values and state.context is None',1),
    ])
    exec(compile(finish,__file__+':unused_control_store','exec'),namespace)
    return type('GlobalLayer' if global_attention else 'LocalLayer',(parent,),
        dict(__init__=namespace['__init__'],finish=namespace['finish']))


LocalLayer=layer_class(False)
GlobalLayer=layer_class(True)


class Stage(stage.Stage):
    def __init__(self,torch,policy,indices,native,total,position_embeddings,GPU_MLP):
        assert indices and sorted(set(indices))==list(indices) and set(GPU_MLP)<=set(indices)
        self.torch,self.policy,self.native=torch,policy,native
        self.layers=[(GlobalLayer if index%6==5 else LocalLayer)(torch,policy,index,native,total,
            position_embeddings[index%6==5],GPU_MLP=index in GPU_MLP) for index in indices]
        self.rows=[tuple(p for p in layer.module.parameters() if p.requires_grad) for layer in self.layers]
