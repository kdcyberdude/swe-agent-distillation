"""Mixed local/global decoder states for the fixed six-document overlap plan.

Reuse screened local rings, shared host records, codecs and global attention.
Each layer's host pool has the stage's actual block capacity; global layers
share the six-document K/V page pool. GPU mixed-decoder proof is still required.
"""
import inspect
import textwrap

try:
    from . import large_sft_static_KV_stage as global_stage
    from . import large_sft_six_document_KV as memory
except ImportError:
    import large_sft_static_KV_stage as global_stage
    import large_sft_six_document_KV as memory

local=global_stage.local


GLOBAL_FINISH_SEAMS=[
    ('report=super().finish()','report=_base_global.finish(self)',1),
    ('before=self.torch.cuda.memory_allocated()',
     "before=self.torch.cuda.memory_stats()['requested_bytes.all.current'];allocated_before=self.torch.cuda.memory_allocated()",1),
    ('released=before-self.torch.cuda.memory_allocated()',
     "released=before-self.torch.cuda.memory_stats()['requested_bytes.all.current']\n    allocated_released=allocated_before-self.torch.cuda.memory_allocated()",1),
    ("assert released==pending_bytes,'Finished global derivative tensors remain referenced'",
     "assert released==pending_bytes and allocated_released>=pending_bytes,f'Global derivative release: requested={released}, expected={pending_bytes}, allocated={allocated_released}'",1),
    ("'finished_FP32_pending_bytes_released':released,'finished_FP32_pending_is_None':True",
     "'finished_FP32_pending_bytes_released':released,'finished_FP32_pending_is_None':True,\n        'finished_FP32_allocated_bytes_released':allocated_released,'pending_release_uses_requested_bytes':True",1),
]


def global_finish_source():
    return local.replace(textwrap.dedent(inspect.getsource(global_stage.parent.GlobalLayer.finish)),GLOBAL_FINISH_SEAMS)


_finish_scope={**vars(global_stage.parent),'_base_global':global_stage.parent.packing.GlobalLayer}
exec(compile(global_finish_source(),__file__+':global_exact_requested_byte_release','exec'),_finish_scope)


class GlobalLayer(global_stage.GlobalLayer):
    finish=_finish_scope['finish']


def retire_local_workspace(layer):
    assert layer.index%6!=5 and layer.values.closed and not layer.values.leases
    frame=layer.frame;torch=layer.torch
    frame.forward_cursor.finish();frame.ring.cursor.finish()
    assert frame.q.dtype==frame.go.dtype==torch.bfloat16
    assert len(frame.statistics)==3 and all(value.dtype==torch.float32 for value in frame.statistics)
    expected=frame.q.numel()*frame.q.element_size()+frame.go.numel()*frame.go.element_size()
    expected+=sum(value.numel()*value.element_size() for value in frame.statistics)
    requested=torch.cuda.memory_stats()['requested_bytes.all.current']
    allocated=torch.cuda.memory_allocated()
    frame.q=frame.go=frame.statistics=None
    requested_drop=requested-torch.cuda.memory_stats()['requested_bytes.all.current']
    allocated_drop=allocated-torch.cuda.memory_allocated()
    # Natural32K lengths need not produce allocator-sized multiples of512.
    # Requested bytes prove tensor release without conflating allocator slack.
    assert requested_drop==expected and allocated_drop>=expected,'Finished local workspace remains referenced'
    return dict(finished_local_requested_bytes_released=requested_drop,
        finished_local_allocated_bytes_released=allocated_drop,finished_local_workspace_is_None=True)


def host_pool(torch,device,pools,index,GPU_MLP,count):
    assert 32<=count<=40
    fields=local.cache.values.ROOT if GPU_MLP else local.cache.values.FIELDS
    elements=1024*sum(width for _,width in fields)
    if index not in pools:
        raw=torch.empty(count*elements,dtype=torch.bfloat16,pin_memory=True)
        views=local.ownership.independent_views(torch,raw.untyped_storage(),elements,count)
        pools[index]=local.ownership.Slots(views,torch.cuda.Stream(device=device))
    pool=pools[index]
    assert len(pool.values)==count and pool.copy_stream.device==device
    assert all(value.numel()==elements for value in pool.values)
    return pool


class Stage(local.parent.Stage):
    reset=global_stage.Stage.reset

    def __init__(self,torch,policy,indices,native,total,position_embeddings,*,pools,KV_pools,
        mapping,host_slots,document,GPU_MLP=(),verify_native_base=True):
        assert indices and sorted(set(indices))==list(indices)
        assert set(GPU_MLP)<=set(indices) and all(index%6!=5 for index in GPU_MLP)
        assert total==memory.TOTALS[document]
        self.torch,self.policy,self.native=torch,policy,native
        device_index=torch.cuda.current_device();device=torch.device('cuda',device_index)
        self.layers=[]
        for index in indices:
            host_pool(torch,device,pools,index,index in GPU_MLP,host_slots)
            if index%6==5:
                if index not in KV_pools:KV_pools[index]=memory.Site(torch,mapping,device_index)
                assert KV_pools[index].pages.mapping==mapping and KV_pools[index].pages.device_index==device_index
                layer=GlobalLayer(torch,policy,index,native,total,position_embeddings[True],
                    pools=pools,KV_pools=KV_pools,mapping=mapping,document=document)
            else:
                layer=local.LocalLayer(torch,policy,index,native,total,position_embeddings[False],
                    pools=pools,document=document,GPU_MLP=index in GPU_MLP,verify_native_base=verify_native_base)
            self.layers.append(layer)
        self.rows=[tuple(p for p in layer.module.parameters() if p.requires_grad) for layer in self.layers]

    def recycle(self,total,positions,document):
        assert total==memory.TOTALS[document]
        assert all(layer.values.closed and not layer.values.leases for layer in self.layers)
        for layer in self.layers:
            if layer.index%6==5:
                layer.frame.release_alias_views();layer.alias_document=document
            layer.values.document=document
        self.reset(total,positions)

    def finish(self):
        report=local.parent.Stage.finish(self)
        workspaces={}
        for layer in self.layers:
            assert layer.values.closed and not layer.values.leases
            assert layer.values.root_reads==(0 if layer.index%6==5 else 31)
            if layer.index%6!=5:workspaces[str(layer.index)]=retire_local_workspace(layer)
        return {**report,'host_mutation_guard':'document/generation/committed-slot-version',
            'finished_local_workspaces':workspaces}
