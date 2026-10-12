"""Owned local-only SDPA registry binding; first warmup Layer33 fixture only."""
from contextlib import contextmanager
import hashlib
from pathlib import Path
import shutil

operation=__import__('baseline32k-small-sft-window-attention-operation-v1')
helper=__import__('grpo-fullcycle-root-default-20261011-baseline32k-small-sft-worker-profile-v6')


class Pilot:
    def __init__(self,torch,plan,output,rank):
        self.torch,self.plan,self.output,self.rank=torch,plan,Path(output),rank
        self.initial_sha=None;self.captured=False;self.capture_written=False
        self.calls={'local':0,'global':0};self.layers={}
        self.attention=operation.create(torch,enabled=True)

    def initial(self,digest):
        helper.require(self.initial_sha is None and digest==self.plan['baseline']['initial_adapter_sha256'][self.rank],
            'Actual original initial adapters match paid native first-step control')
        self.initial_sha=digest

    def capture(self,module,q,k,v,y):
        if self.rank!=2 or module.layer_idx!=33 or self.captured:return
        helper.require(self.initial_sha is not None,'Original digest joined before first warmup attention')
        self.captured=True
        maximum=512*2**20
        estimated=sum(t.numel()*t.element_size() for t in (q,k,v,y))+y.numel()*y.element_size()
        helper.require(estimated<=maximum and shutil.disk_usage(helper.ROOT).free>=8*2**30+maximum,
            'Warmup retained operands fit512MiB with8GiB remaining disk headroom')
        # CPU copy comes before any contiguous conversion. Retain no extra GPU
        # clones or q/G alias beyond the callback's normal argument lifetime.
        cpu={name:t.detach().to('cpu').contiguous() for name,t in (('query',q),('key',k),('value',v),('output',y))}
        metadata=dict(source_repetition=0,layer=33,rank=2,kind='local',groups=8,dimension=256,
            window=512,scale=1.0,dropout=0.0,softcap=None,actual_initial_adapter_sha256=self.initial_sha,
            original_strides={name:list(t.stride()) for name,t in (('query',q),('key',k),('value',v),('output',y))},
            shapes={name:list(t.shape) for name,t in (('query',q),('key',k),('value',v),('output',y))},
            shared_KV_original_graph_preserved=True,inputs=self.plan['inputs'],inputs_sha256=self.plan['inputs_sha256'],
            provenance='First source-ordered Layer33 call in original repetition0 reset warmup. Real downstream masked-loss incoming, before measured reset/Adam1; current window candidate primal. No standalone attention FP32 qualification.',
            dtype='BF16',GPU_contiguous_or_clone_added=False,scope='Warmup diagnostic capture only; measured update capture disabled')
        def incoming_hook(incoming):
            helper.require(not self.capture_written,'One original incoming publication')
            cpu['upstream_gradient']=incoming.detach().to('cpu').contiguous()
            metadata['original_incoming_stride']=list(incoming.stride())
            metadata['shapes']['upstream_gradient']=list(incoming.shape)
            metadata['actual_payload_tensor_bytes']=sum(t.numel()*t.element_size() for t in cpu.values())
            helper.require(metadata['actual_payload_tensor_bytes']<=maximum,'Bounded actual captured operands')
            from safetensors.torch import save_file
            directory=self.output/'warmup-local33';directory.mkdir(exist_ok=False)
            path=directory/'operands.safetensors';save_file(cpu,str(path));cpu.clear()
            digest=hashlib.sha256()
            with path.open('rb') as file:
                for block in iter(lambda:file.read(2**20),b''):digest.update(block)
            metadata['payload']=dict(path=str(path),bytes=path.stat().st_size,sha256=digest.hexdigest())
            helper.write(directory/'metadata.json',metadata);self.capture_written=True
            return None
        y.register_hook(incoming_hook)

    @contextmanager
    def binding(self,gemma):
        torch=self.torch;registry=gemma.ALL_ATTENTION_FUNCTIONS;original=registry['sdpa']
        helper.require('sdpa' not in registry._local_mapping
            and original.__module__=='transformers.integrations.sdpa_attention','Owned original SDPA registry, no overlapping replacement')
        def forward(module,query,key,value,attention_mask,dropout=0.0,scaling=None,**kwargs):
            kind='local' if module.is_sliding else 'global'
            self.calls[kind]+=1;layer=int(module.layer_idx);self.layers[layer]=self.layers.get(layer,0)+1
            if kind=='global':
                return original(module,query,key,value,attention_mask,dropout=dropout,scaling=scaling,**kwargs)
            helper.require(module.head_dim==256 and module.sliding_window==512 and module.is_causal
                and dropout==0 and scaling==1.0 and kwargs.get('softcap') is None
                and kwargs.get('position_bias') is None and not kwargs.get('output_attentions',False)
                and attention_mask is not None and list(attention_mask.shape)==[1,1,query.shape[2],query.shape[2]]
                and not attention_mask.requires_grad,
                'Only source-pinned unpadded/no-cache text-loop local causal512, no score modifications')
            # Original main calls text(input_ids=ids,use_cache=False) without
            # attention_mask, packing or position overrides. Root/source proof
            # pins that contract; do not expose this as an arbitrary-mask API.
            y=self.attention(query,key,value);self.capture(module,query,key,value,y)
            return y,None
        registry['sdpa']=forward
        try:yield
        finally:
            helper.require(registry['sdpa'] is forward,'Owned local registry binding changed')
            del registry['sdpa']
            helper.require(registry['sdpa'] is original,'Original global/local SDPA registry restored')

    def report(self):
        value=dict(rank=self.rank,calls=self.calls,per_layer=self.layers,initial_adapter_sha256=self.initial_sha,
            capture_written=self.capture_written,capture_expected=self.rank==2,
            global_SDPA_unchanged=True,original_shared_KV_autograd=True,absolute_FP32_qualification_held=True,
            original_full_SFT_flags_preserved=True,numerical_qualified=False,quality_qualified=False)
        value['passed']=self.calls=={'local':112,'global':28} and self.layers=={i:4 for i in range(35)}
        value['passed'] &= self.capture_written if self.rank==2 else not self.capture_written
        helper.write(self.output/f'rank{self.rank}.window-binding.json',value)
        helper.require(value['passed'],'All35 original layers/warmup+reset oneupdate+checkpoint replay and owned capture completed')
        return value
