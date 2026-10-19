"""Global decoder prototype with shared host slots and retired FP32 pending.

Use the screened single-product high-only P/dS frame. Each document keeps its
own normalized K/V and statistics. Release finished derivative buffers after
the backward cursor/context close, before another document starts backward.
K/V paging and a distributed overlap executor remain separate work.
"""
import inspect
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_shared_local_stage as local
    from . import large_sft_global_native_pack_layer as packing
    from . import large_sft_single_bf16_high_frame as attention
except ImportError:
    import large_sft_shared_local_stage as local
    import large_sft_global_native_pack_layer as packing
    import large_sft_single_bf16_high_frame as attention


class GlobalLayer(packing.GlobalLayer):
    def __init__(self,*args,pools,document,GPU_MLP=False):
        assert not GPU_MLP
        index=args[2]
        def shared_cache(torch,device,unused_stream,*,GPU_MLP=False):
            assert not GPU_MLP
            pool=local.select_pool(torch,device,pools,index,False)
            return local.cache.Cache(torch,device,pool.copy_stream,pool=pool,document=document)
        fields=SimpleNamespace(**{**vars(local.cache.values),'Cache':shared_cache})
        original=packing.GlobalLayer.__init__
        initialize=FunctionType(original.__code__,{**original.__globals__,'values':fields,
            '_global_provider':attention.provider},'__init__',original.__defaults__,original.__closure__)
        initialize.__kwdefaults__=original.__kwdefaults__
        initialize(self,*args,GPU_MLP=False);self.stream=self.values.stream

    def begin_backward(self):
        self.values.freeze();super().begin_backward()

    def finish(self):
        report=super().finish()
        self.frame.backward_cursor.finish();assert self.frame.context is None
        assert self.values.root_reads==0 and not self.values.leases
        backend=inspect.getclosurevars(self.frame.backward_operation.__globals__['_joint']).nonlocals['backend']
        assert backend.__name__=='sft_single_BF16_high_PDS'
        assert self.frame.pending is not None and all(value.dtype==self.torch.float32 for value in self.frame.pending)
        pending_bytes=sum(value.numel()*value.element_size() for value in self.frame.pending)
        before=self.torch.cuda.memory_allocated()
        self.frame.pending=None
        released=before-self.torch.cuda.memory_allocated()
        assert released==pending_bytes,'Finished global derivative tensors remain referenced'
        return {**report,'actual_high_only_PDS_backend':backend.__name__,
            'finished_FP32_pending_bytes_released':released,'finished_FP32_pending_is_None':True}


_global=SimpleNamespace(**{**vars(packing.global_layer),'provider':attention.provider})
_fast=SimpleNamespace(**{**vars(packing.parent.stage.fast),'global_layer':_global})
_original_frames=local.parent.parent.reset_frames
_reset_frames=FunctionType(_original_frames.__code__,{**_original_frames.__globals__,'fast':_fast},'reset')
_original_reset=local.parent.Stage.reset
_reset=FunctionType(_original_reset.__code__,{**_original_reset.__globals__,'reset_frames':_reset_frames},'reset',
    _original_reset.__defaults__,_original_reset.__closure__)


class Stage(local.Stage):
    reset=_reset

    def __init__(self,torch,policy,indices,native,total,position_embeddings,*,pools,document,
        GPU_MLP=(),verify_native_base=True):
        assert indices and sorted(set(indices))==list(indices) and all(index%6==5 for index in indices)
        assert not GPU_MLP
        self.torch,self.policy,self.native=torch,policy,native
        self.layers=[GlobalLayer(torch,policy,index,native,total,position_embeddings[True],
            pools=pools,document=document) for index in indices]
        self.rows=[tuple(p for p in layer.module.parameters() if p.requires_grad) for layer in self.layers]

    def finish(self):
        report=local.parent.Stage.finish(self)
        return {**report,'host_mutation_guard':'document/generation/committed-slot-version'}
