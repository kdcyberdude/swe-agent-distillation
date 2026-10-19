"""Warm-only actual global47/Doc2 inputs and fixed selected output derivatives.

CPU foundation only. A future source-pinned worker must bind this around its
reset warm-up, export before measurement, and include its CPU bytes in the
unchanged host cap. No arithmetic, GPU, performance or quality admission here.
"""
from contextlib import contextmanager
import hashlib
import inspect
import json
from pathlib import Path

try:
    from . import large_sft_capture_oracle_probe as oracle
except ImportError:
    import large_sft_capture_oracle_probe as oracle


class Capture:
    def __init__(self,torch,total):
        assert type(total) is int and 1<=total<=32212
        self.torch,self.total=torch,total
        self.positions=oracle.positions(total)
        self.query_heads=[*range(8),*range(24,32)];self.kv_heads=[0,3]
        self.forward_position=0;self.backward_position=total
        self.values={};self.samples={};self.packets=[];self.bound=None

    def initialize(self):
        torch=self.torch;total=self.total
        self.values={name:torch.empty(shape,dtype=torch.bfloat16,device='cpu') for name,shape in dict(
            Q=(1,32,total,512),K=(1,4,total,512),V=(1,4,total,512),gO=(1,total,32,512)).items()}
        self.samples={name:torch.empty((len(self.query_heads if name in ('Y','gQ') else self.kv_heads),len(self.positions),512),
            dtype=torch.bfloat16,device='cpu') for name in ('Y','gQ','gK','gV')}

    def sample(self,name,value,start,end):
        selected=[(i,p-start) for i,p in enumerate(self.positions) if start<=p<end]
        if not selected:return
        torch=self.torch;indices=torch.tensor([p for _,p in selected],device=value.device)
        heads=self.query_heads if name in ('Y','gQ') else self.kv_heads
        head_indices=torch.tensor(heads,device=value.device)
        if name=='Y':
            actual=value[0].index_select(0,indices).index_select(1,head_indices).transpose(0,1)
        else:actual=value.index_select(2,indices)[0].index_select(0,head_indices)
        actual=actual.detach().cpu()
        for column,(destination,_) in enumerate(selected):self.samples[name][:,destination].copy_(actual[:,column])

    def check_packet(self,row,phase,start,length):
        assert row['repetition']==0 and row['document']==2 and row['phase']==phase
        assert row['start']==start and row['end']==start+length<=self.total
        assert 0<length<=1024

    def forward(self,row,q,k,v,start,result):
        torch=self.torch;length=q.shape[2];end=start+length
        self.check_packet(row,'F',start,length);assert start==self.forward_position
        if not self.values:self.initialize()
        for name,value,heads in (('Q',q,32),('K',k,4),('V',v,4)):
            assert value.dtype==torch.bfloat16 and tuple(value.shape)==(1,heads,length,512)
            self.values[name][:,:,start:end].copy_(value.detach())
        assert result.dtype==torch.bfloat16 and tuple(result.shape)==(1,length,32,512)
        self.sample('Y',result,start,end)
        self.packets.append(dict(phase='F',start=start,end=end,source_strides={name:list(value.stride()) for name,value in (('Q',q),('K',k),('V',v))}))
        self.forward_position=end

    def backward(self,row,q,incoming,start,result):
        torch=self.torch;length=q.shape[2];end=start+length
        self.check_packet(row,'B',start,length)
        assert self.forward_position==self.total and end==self.backward_position
        assert q.dtype==incoming.dtype==torch.bfloat16
        assert tuple(q.shape)==(1,32,length,512) and tuple(incoming.shape)==(1,length,32,512)
        actual=q.detach().cpu()
        assert torch.equal(actual.view(torch.int16),self.values['Q'][:,:,start:end].view(torch.int16)),'Warm forward/replay Q words differ'
        self.values['gO'][:,start:end].copy_(incoming.detach())
        for name,value,heads in zip(('gQ','gK','gV'),result,(32,4,4),strict=True):
            assert value.dtype==torch.bfloat16 and tuple(value.shape)==(1,heads,length,512)
            self.sample(name,value,start,end)
        self.packets.append(dict(phase='B',start=start,end=end,source_strides=dict(Q=list(q.stride()),gO=list(incoming.stride()))))
        self.backward_position=start

    def restore(self):
        if self.bound is None:return
        frame,forward,backward,wrapped_forward,wrapped_backward=self.bound
        assert frame.forward is wrapped_forward and frame.backward is wrapped_backward
        frame.forward,frame.backward=forward,backward;self.bound=None

    @contextmanager
    def binding(self,frame,active):
        assert self.bound is None
        forward,backward=frame.forward,frame.backward
        def selected(value,row):
            return row['repetition']==0 and row['document']==2 and inspect.getclosurevars(type(value).begin_backward).nonlocals['layer'].index==47
        def wrapped_forward(value,q,k,v,start):
            result=forward(value,q,k,v,start);row=active()
            if selected(value,row):self.forward(row,q,k,v,start,result)
            return result
        def wrapped_backward(value,q,incoming,start):
            result=backward(value,q,incoming,start);row=active()
            if selected(value,row):self.backward(row,q,incoming,start,result)
            return result
        self.bound=frame,forward,backward,wrapped_forward,wrapped_backward
        frame.forward,frame.backward=wrapped_forward,wrapped_backward
        try:yield self
        finally:self.restore()

    def snapshot(self):
        assert self.forward_position==self.total and self.backward_position==0
        assert len([row for row in self.packets if row['phase']=='F'])==len([row for row in self.packets if row['phase']=='B'])
        assert all(bool(self.torch.isfinite(value).all()) for value in (*self.values.values(),*self.samples.values()))
        assert bool(self.values['gO'].ne(0).any()),'Representative actual incoming must be nonzero'
        return self.values,self.samples

    def export(self,directory,lineage):
        from safetensors.torch import save_file
        assert self.total==32212 and lineage['seed']==7 and lineage['repetition']==0
        assert lineage['document']==2 and lineage['layer']==47 and lineage['physical_gpu']==4
        values,samples=self.snapshot();self.restore()
        directory=Path(directory);directory.mkdir(exist_ok=False)
        def sha(path):
            with path.open('rb') as file:return hashlib.file_digest(file,'sha256').hexdigest()
        def save(name,tensors):
            path=directory/(name+'.safetensors');save_file(tensors,str(path))
            return dict(path=str(path),sha256=sha(path))
        try:
            tensors={}
            for name,value in values.items():
                tensors[name]={**save(name,{name:value}), 'shape':list(value.shape),'stride':list(value.stride()),
                    'dtype':str(value.dtype),'logical_bytes':value.numel()*value.element_size()}
            report=dict(schema='large_sft_fresh_global47_attention_capture_v1',lineage=lineage,tensors=tensors,
                actual_model_samples=save('actual_model_samples',samples),positions=self.positions,
                query_heads=self.query_heads,kv_heads=self.kv_heads,source_packet_strides=self.packets,
                all_forward_replay_Q_words_exact=True,canonical_CPU_storage=True,original_packet_strides_retained=True,
                all_retained_operands_and_samples_finite=True,incoming_nonzero=True,native_frame_methods_restored=self.bound is None,
                original_FP64_policy=oracle.PREDECLARED_POLICY,additional_FP64_KV_groups=[3],
                window=None,scale=1.,dropout=0.,reset_warmup_only=True,measured_update_capture=False,
                frozen_weights_exported=False,arithmetic_qualified=False,MFU_qualified=False)
            path=directory/'manifest.json'
            with path.open('x') as file:file.write(json.dumps(report,indent=2,allow_nan=False)+'\n')
            self.values.clear();self.samples.clear()
            return dict(path=str(path),sha256=sha(path))
        finally:self.restore()
