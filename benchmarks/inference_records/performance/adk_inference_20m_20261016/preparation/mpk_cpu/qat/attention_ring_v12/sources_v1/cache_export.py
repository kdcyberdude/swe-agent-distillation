"""Native TRITON_ATTN pagedBF16→multihead ring copy, no math/precision change.

Planning/import is CPU-only. pack() allocates/copies ONLY inside an explicitly
primary-admitted native forward observer while actual cache/block table are live.
"""
from dataclasses import dataclass
BACKEND='vllm.v1.attention.backends.triton_attn.TritonAttentionImpl'
@dataclass(frozen=True)
class Plan:
    layer:int
    epoch:str
    start:int
    stop:int
    slots:int
    NK:int
    D:int
    source_shape:tuple
    source_stride:tuple
    pages:tuple
    offsets:tuple
    destination_slots:tuple

def plan(config,layer,epoch,block_table,shape,stride,seq_len,max_new_tokens,backend):
    c=config['text_config']
    if (c['num_hidden_layers'],c['num_attention_heads'],c['num_key_value_heads'],c['num_global_key_value_heads'],c['sliding_window'],c['num_kv_shared_layers'])!=(60,32,16,4,1024,0):raise ValueError('original31B geometry required')
    if backend!=BACKEND or not isinstance(epoch,str) or not epoch or type(layer)is not int or not 0<=layer<60:raise ValueError('actual native owner/epoch/backend required')
    if type(seq_len)is not int or not 1<=seq_len<32768 or type(max_new_tokens)is not int or not 1<=max_new_tokens<=min(512,32768-seq_len):raise ValueError('original remaining32K cap including native firsttoken required')
    full=c['layer_types'][layer]=='full_attention';nk,d,slots=(4,512,32768) if full else (16,256,1024)
    if len(shape)!=4 or len(stride)!=4 or any(type(x)is not int or x<1 for x in (*shape,*stride)) or shape[1]!=nk or shape[3]!=2*d or stride[-1]!=1:raise ValueError('actual logical native BF16[B,H,N,2D] metadata required')
    extent=1
    for size,step in sorted(zip(shape,stride),key=lambda pair:pair[1]):
        if size>1 and step<extent:raise ValueError('native cache heads/tokens internally overlap')
        extent+=(size-1)*step
    blocks,_,block_size,_=shape
    if len(block_table)<(seq_len+block_size-1)//block_size:raise ValueError('logical native block table truncated')
    start=0 if full else max(0,seq_len-1024);pages=[];offsets=[];destination=[]
    for t in range(start,seq_len):
        page=block_table[t//block_size]
        if type(page)is not int or not 0<=page<blocks:raise ValueError('required native page missing')
        pages.append(page);offsets.append(t%block_size);destination.append(t%slots)
    if len(set(destination))!=len(destination):raise ValueError('prefill scatter overwrites an active ring slot')
    return Plan(layer,epoch,start,seq_len,slots,nk,d,tuple(shape),tuple(stride),tuple(pages),tuple(offsets),tuple(destination))

def span(tensor):
    storage=tensor.untyped_storage();pointer=int(tensor.data_ptr());base=int(storage.data_ptr());capacity=int(storage.nbytes());width=int(tensor.element_size());offset=int(tensor.storage_offset())*width
    shape=tuple(tensor.shape);stride=tuple(tensor.stride())
    if len(shape)!=len(stride) or width!=2 or any(n<1 or s<1 for n,s in zip(shape,stride)):raise ValueError('actual BF16 positive tensor layout required')
    extent=1
    for size,step in sorted(zip(shape,stride),key=lambda pair:pair[1]):
        if size>1 and step<extent:raise ValueError('internal tensor head/token overlap')
        extent+=(size-1)*step
    end=pointer+extent*width
    if pointer<=0 or pointer!=base+offset or offset<0 or offset%width or end>base+capacity or end>=2**64:raise ValueError('actual root pointer/capacity rejected')
    return pointer,end

def disjoint(*tensors):
    ranges=[span(t) for t in tensors]
    for i,(a,b) in enumerate(ranges):
        for x,y in ranges[i+1:]:
            if a<y and x<b:raise ValueError('native/ring key/value actual intervals overlap')

def pack(cache,p,stream,epoch):
    import torch
    if epoch!=p.epoch or cache.dtype!=torch.bfloat16 or cache.device.type!='cuda' or tuple(cache.shape)!=p.source_shape or tuple(cache.stride())!=p.source_stride:raise ValueError('native export epoch/shape/stride/precision changed')
    if not isinstance(p,Plan) or (p.D,p.NK,p.slots) not in ((256,16,1024),(512,4,32768)) or not 0<=p.start<p.stop<32768:
        raise ValueError('validated original ring plan required')
    expected_start=max(0,p.stop-1024) if p.slots==1024 else 0
    count=p.stop-p.start
    if p.start!=expected_start or len(p.pages)!=count or len(p.offsets)!=count or p.destination_slots!=tuple(t%p.slots for t in range(p.start,p.stop)) or any(not 0<=page<p.source_shape[0] for page in p.pages) or p.offsets!=tuple(t%p.source_shape[2] for t in range(p.start,p.stop)):
        raise ValueError('ring gather/scatter plan changed')
    span(cache) # validate native root capacity before any destination allocation
    if stream.device!=cache.device:raise ValueError('existing original producer stream/device required')
    with torch.cuda.stream(stream):
        keys=torch.empty((p.slots,p.NK,p.D),dtype=torch.bfloat16,device=cache.device);values=torch.empty_like(keys)
        disjoint(cache,keys,values)
        pages=torch.tensor(p.pages,dtype=torch.int64,device=cache.device);offsets=torch.tensor(p.offsets,dtype=torch.int64,device=cache.device);slots=torch.tensor(p.destination_slots,dtype=torch.int64,device=cache.device)
        # Advanced indexing uses actual padded native strides. Never flatten or
        # reshape the full native allocation; only active tokens are gathered.
        source_k=cache[pages,:,offsets,:p.D];source_v=cache[pages,:,offsets,p.D:]
        if tuple(source_k.shape)!=(p.stop-p.start,p.NK,p.D) or source_v.shape!=source_k.shape:raise ValueError('actual gather head/token ordering differs')
        keys.index_copy_(0,slots,source_k);values.index_copy_(0,slots,source_v)
        ready=torch.cuda.Event();ready.record(stream)
    return {'k':keys,'v':values,'owner':p.layer,'epoch':p.epoch,'valid_start':p.start,'valid_stop':p.stop,'next_position':p.stop,'slots':p.slots,'NK':p.NK,'D':p.D,'source_backend':BACKEND,'source_shape':p.source_shape,'source_stride':p.source_stride,'producer_event':ready,'source_sequence_length':p.stop,'rewind_allowed':False}

class Progress:
    """Fresh sequential bridge contract only; no resumption/cancellation support."""
    def __init__(self,p,max_new_tokens):
        if not 1<=max_new_tokens<=min(512,32768-p.stop):raise ValueError('remaining32K cap')
        self.plan=p;self.position=p.stop;self.remaining_steps=max_new_tokens-1
    def before_step(self,position,epoch):
        if epoch!=self.plan.epoch or position!=self.position or not self.remaining_steps or position>=32768:raise ValueError('stale epoch/rewind/skipped/finished position')
        first=max(0,position-1023) if self.plan.slots==1024 else 0
        return tuple((t,t%self.plan.slots) for t in range(first,position+1))
    def complete_step(self,position,epoch):
        self.before_step(position,epoch);self.position+=1;self.remaining_steps-=1
