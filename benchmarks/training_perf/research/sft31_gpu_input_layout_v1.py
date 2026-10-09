"""Default-off research seam: immutable host row-major cache -> exact CUDA layout.

Installed only in an isolated native module before its first native use. Original
repack/permutation/final GPU cache/native forward and dense input VJP are unchanged.
"""
HOST_LIMIT_BYTES=306561024
from pathlib import Path


def require(condition,message):
    if not condition:raise RuntimeError(message)


class RowMajorLayout:
    def __init__(self,native):
        self.native=native
        self.layer=None
        self.rows={}
        self.versions={}
        self.bytes=0
        self.stats={'host_rowmajor_peak_bytes':0,'host_rowmajor_hits':0,
            'host_rowmajor_misses':0,'host_rowmajor_evictions':0,
            'logical_uploaded_bytes':0,'logical_group_input_bytes':0,'GPU_layout_calls':0}
        self.device=None
        self.source_identity=None

    def clear(self):
        self.rows.clear();self.versions.clear();self.layer=None;self.bytes=0

    def readout(self):
        return dict(self.stats,host_rowmajor_bytes=self.bytes,current_layer=self.layer,
            host_stem_entries=len(self.rows),host_limit_bytes=HOST_LIMIT_BYTES,
            cache_contains_CUDA_tensors=False,device_index=self.device)

    def __call__(self,spec):
        import torch
        from safetensors import safe_open
        require(self.native.checkpoint_stat(spec['path'])==spec['checkpoint_stat'],'Immutable checkpoint stat changed')
        identity=(str(Path(spec['path']).resolve()),tuple(spec['checkpoint_stat']))
        if self.source_identity is None:self.source_identity=identity
        require(identity==self.source_identity,'Immutable checkpoint identity changed')
        device=torch.device('cuda',torch.cuda.current_device())
        if self.device is None:self.device=device.index
        require(device.index==self.device,'One current rank CUDA device only')
        if self.layer!=spec['layer']:
            if self.rows:self.stats['host_rowmajor_evictions']+=1
            self.clear();self.layer=spec['layer']
        unique=tuple(dict.fromkeys(spec['group_stems']))
        missing=[stem for stem in unique if stem not in self.rows]
        if missing:
            with safe_open(spec['path'],framework='pt',device='cpu') as reader:
                for stem in missing:
                    q=reader.get_tensor(stem+'.weight_packed')
                    scales=reader.get_tensor(stem+'.weight_scale')
                    require(q.device.type==scales.device.type=='cpu' and q.dtype==torch.int32
                        and scales.dtype==torch.bfloat16 and q.is_contiguous() and scales.is_contiguous()
                        and not q.requires_grad and not scales.requires_grad,'Checkpoint rowmajor contract changed')
                    require(q.shape[0]==scales.shape[0] and q.shape[1]*8==scales.shape[1]*32,'q/scales original axes differ')
                    size=q.numel()*q.element_size()+scales.numel()*scales.element_size()
                    require(self.bytes+size<=HOST_LIMIT_BYTES,'One-layer host rowmajor cache bound exceeded')
                    self.rows[stem]=(q,scales);self.versions[stem]=(q._version,scales._version)
                    self.bytes+=size
            self.stats['host_rowmajor_misses']+=1
            self.stats['host_rowmajor_peak_bytes']=max(self.stats['host_rowmajor_peak_bytes'],self.bytes)
        else:self.stats['host_rowmajor_hits']+=1
        n,k=spec['group_shape']
        require(sum(self.rows[stem][0].shape[0] for stem in spec['group_stems'])==n,'Ordered grouped N changed')
        for stem in unique:
            q,scales=self.rows[stem]
            require(q.shape[1]==k//8 and scales.shape[1]==k//32
                and (q._version,scales._version)==self.versions[stem],'Immutable cached source changed')
        # Only this call retains CUDA staging tensors. Preserve repeated K in the
        # ordered cat list, even though its immutable source/upload is deduplicated.
        uploaded={stem:self.rows[stem][0].to(device) for stem in unique}
        self.stats['logical_uploaded_bytes']+=sum(t.numel()*t.element_size() for t in uploaded.values())
        q_layout=torch.cat([uploaded[stem] for stem in spec['group_stems']],dim=0).t().contiguous()
        del uploaded
        uploaded={stem:self.rows[stem][1].to(device) for stem in unique}
        self.stats['logical_uploaded_bytes']+=sum(t.numel()*t.element_size() for t in uploaded.values())
        s_layout=torch.cat([uploaded[stem] for stem in spec['group_stems']],dim=0).t().contiguous()
        del uploaded
        require(q_layout.dtype==torch.int32 and tuple(q_layout.shape)==(k//8,n)
            and s_layout.dtype==torch.bfloat16 and tuple(s_layout.shape)==(k//32,n)
            and q_layout.device==s_layout.device==device,'Final CUDA layouts changed axes/dtype/device')
        self.stats['logical_group_input_bytes']+=n*k*9//16
        self.stats['GPU_layout_calls']+=1
        return q_layout,s_layout


def install(native):
    """Explicit research opt-in; preserves the entire original native preparation."""
    require(not native._CPU_PREPARED_MIRROR_ENABLED and native._CPU_INPUT_LAYOUT_CACHE_ENABLED
        and not native._CPU_CACHE and not native._GPU_CACHE
        and native._METRICS['native_forward_calls']==0,'Select before GPU-only native use')
    handler=RowMajorLayout(native)
    native._cpu_input_layout=handler
    original_clear=native.clear_native_marlin_caches
    def clear():
        original_clear();handler.clear()
    native.clear_native_marlin_caches=clear
    native.gpu_rowmajor_layout_readout=handler.readout
    return handler
