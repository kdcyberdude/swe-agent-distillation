"""Executable CPU-validated binding bridge for admitted E2B native workers.

No Torch/CUDA imports or initialization. inspect_tensor only inspects already
created tensors when called by the primary-admitted worker. This module does not
implement sampling, prefill, or scheduling; those remain native/MPK responsibilities.
"""
from dataclasses import dataclass
import hashlib
import threading

MAX_CONTEXT=32768
COMPACTION=24576
BACKEND='vllm.v1.attention.backends.triton_attn.TritonAttentionImpl'

@dataclass(frozen=True)
class Binding:
    name:str
    pointer:int
    storage_pointer:int
    storage_bytes:int
    offset_bytes:int
    shape:tuple
    stride:tuple
    element_bytes:int
    dtype:str
    writable:bool
    device_type:str = 'cuda'
    device_index:int = 0

    @property
    def end(self):
        elements=1+sum((n-1)*s for n,s in zip(self.shape,self.stride))
        return self.pointer+elements*self.element_bytes

    def validate(self):
        if self.device_type!='cuda' or type(self.device_index)is not int or self.device_index<0:
            raise ValueError(f'{self.name}: actual CUDA tensor metadata required')
        if len(self.shape)!=len(self.stride) or any(type(n)is not int or n<1 for n in self.shape) or any(type(s)is not int or s<1 for s in self.stride):
            raise ValueError(f'{self.name}: invalid shape/stride')
        if self.element_bytes not in (2,8) or self.dtype not in ('torch.bfloat16','torch.int64') or (self.dtype=='torch.bfloat16')!=(self.element_bytes==2):
            raise ValueError(f'{self.name}: unsupported original precision')
        if any(type(x)is not int for x in (self.pointer,self.storage_pointer,self.storage_bytes,self.offset_bytes)):
            raise ValueError(f'{self.name}: noninteger storage metadata')
        if self.storage_pointer<=0 or self.storage_bytes<1 or self.offset_bytes<0 or self.offset_bytes%self.element_bytes:
            raise ValueError(f'{self.name}: invalid root storage')
        if self.pointer!=self.storage_pointer+self.offset_bytes or self.pointer%self.element_bytes or self.end>self.storage_pointer+self.storage_bytes or self.end>=2**64:
            raise ValueError(f'{self.name}: pointer/capacity mismatch')
        return self


def inspect_tensor(name,tensor,writable=False):
    """Read actual existing tensor/storage metadata; never allocate or query CUDA."""
    storage=tensor.untyped_storage()
    b=Binding(name,int(tensor.data_ptr()),int(storage.data_ptr()),int(storage.nbytes()),
        int(tensor.storage_offset())*int(tensor.element_size()),tuple(tensor.shape),
        tuple(tensor.stride()),int(tensor.element_size()),str(tensor.dtype),writable,
        str(tensor.device.type),int(tensor.device.index))
    return b.validate()


def validate_bindings(bindings):
    values=list(bindings.values())
    for value in values:value.validate()
    # For starts in ascending order, any prior interval overlaps exactly when
    # its end exceeds this start. Read-only overlaps are allowed; a writable
    # interval must be disjoint from every prior interval, and a read-only one
    # must be disjoint from every prior writable interval. Cache each span once.
    farthest=writable=None
    for value in sorted(values,key=lambda value:value.pointer):
        prior=farthest if value.writable else writable
        if prior is not None and value.pointer<prior[0]:
            raise ValueError(f'unsafe external tensor overlap: {prior[1]}/{value.name}')
        end=value.end
        if farthest is None or end>farthest[0]:farthest=(end,value.name)
        if value.writable and (writable is None or end>writable[0]):writable=(end,value.name)
    return bindings


def digest_tokens(tokens):
    if any(type(t)is not int or not 0<=t<262144 for t in tokens):raise ValueError('original E2B token IDs required')
    return hashlib.sha256(b''.join(t.to_bytes(4,'little') for t in tokens)).hexdigest()


def owner_for(layer,layer_types):
    if not 0<=layer<35:raise ValueError('invalid layer')
    if layer<15:return layer
    return 14 if layer_types[layer]=='full_attention' else 13


class E2BBridge:
    """One request, one GPU, exact exported epoch. Cancel/rebind fail closed."""
    def __init__(self,export,layer_types,expected_uuid,epoch,max_new_tokens,eos_ids):
        expected_layers=tuple('full_attention' if i%5==4 else 'sliding_attention' for i in range(35))
        if tuple(layer_types)!=expected_layers or not expected_uuid.startswith('GPU-') or not epoch:
            raise ValueError('explicit model/UUID/epoch required')
        if export.get('uuid')!=expected_uuid or export.get('batch_size')!=1 or type(export.get('device_index')) is not int:
            raise ValueError('wrong physical GPU or unsupported concurrent request')
        if set(eos_ids)!={1,106,50}:raise ValueError('original generation_config EOS set required')
        self.eos_ids=frozenset(eos_ids)
        self.export=export;self.layer_types=tuple(layer_types);self.epoch=epoch
        self.thread_id=threading.get_ident();self.stream=None
        self.prompt=tuple(export['prompt_token_ids']);p=len(self.prompt)
        if p!=export['prompt_length'] or not 1<=p<MAX_CONTEXT:raise ValueError('combined32K export prompt invalid')
        digest_tokens(self.prompt)
        first=export['first_token_id'];digest_tokens((first,))
        if set(export['owners'])!=set(range(15)):raise ValueError('missing/extra original owner cache')
        self.bindings={};self.tensors={};self.valid_ranges={};self.producer_events=[]
        self._metadata_guard=None
        def bind(name,tensor,writable=False):
            self.tensors[name]=tensor;self.bindings[name]=inspect_tensor(name,tensor,writable)
            if self.bindings[name].device_index!=export['device_index']:raise ValueError('cross-device native tensor binding')
        for name,t in export['model_tensors'].items():bind(name,t)
        for kind,t in export['rope'].items():bind('rope.'+kind,t)
        for i,cache in export['owners'].items():
            d=512 if layer_types[i]=='full_attention' else 256
            start=0 if d==512 else max(0,p-512)
            if (cache['head_dim'],cache['valid_start'],cache['valid_stop'],cache['position'],cache['source_seq_len'],cache['source_backend'])!=(d,start,p,p,p,BACKEND):
                raise ValueError('native cache validity/position/backend mismatch')
            shape=tuple(cache['native_cache_shape']);stride=tuple(cache['native_cache_stride'])
            if len(shape)!=4 or shape[1]!=1 or shape[2]<1 or shape[3]!=2*d or len(stride)!=4 or any(s<1 for s in stride):
                raise ValueError('native TRITON_ATTN cache layout invalid')
            blocks=cache['block_table_pages']
            if len(blocks)!=p-start or any(type(b)is not int or not 0<=b<shape[0] for b in blocks):
                raise ValueError('native active block table invalid')
            for key in ('k','v'):
                name=f'cache.{i}.{key}';bind(name,cache[key],True);b=self.bindings[name]
                if b.shape!=(MAX_CONTEXT,d) or b.stride!=(d,1) or b.dtype!='torch.bfloat16':
                    raise ValueError('original contiguous BF16 cache required')
            if 'producer_event' not in cache:raise ValueError('native cache copy completion event required')
            self.producer_events.append(cache['producer_event'])
            self.valid_ranges[i]=(start,p)
        validate_bindings(self.bindings)
        if type(max_new_tokens)is not int or not 1<=max_new_tokens<=MAX_CONTEXT-p:
            raise ValueError('original remaining-context generation cap required')
        self.max_new_tokens=max_new_tokens
        self.generated=(first,);self.state='finished' if first in self.eos_ids or max_new_tokens==1 else 'ready';self.suspended_digest=None
        self._require_live()

    def _require_live(self):
        # Exporter must retain original model/cache objects through this bridge.
        if threading.get_ident()!=self.thread_id:raise RuntimeError('cross-thread/concurrent bridge use unsupported')
        if self.state=='cancelled' or self.export.get('released',False):raise RuntimeError('native export lease invalidated')

    @property
    def position(self):return len(self.prompt)+len(self.generated)-1

    def bind_runtime(self,runtime):
        """Attach actual native references with pinned PersistentKernel.attach_input.

        Returned DTensors feed the model lowerer. This performs graph binding,
        not compilation/launch or a fabricated decode. Caller binds token/position
        and obtains output tensors through the actual lowerer.
        """
        self._require_live()
        if self.state not in ('ready','finished'):raise RuntimeError('bridge not ready')
        current={name:inspect_tensor(name,t,self.bindings[name].writable) for name,t in self.tensors.items()}
        validate_bindings(current)
        if current!=self.bindings:raise ValueError('external tensor storage changed after export')
        descriptors={name:runtime.attach_input(tensor,name=name) for name,tensor in self.tensors.items()}
        self.runtime=runtime;self.descriptors=descriptors
        return descriptors

    def wait_ready(self,stream):
        """Admitted caller supplies an existing CUDA stream; wait for native copies."""
        self._require_live()
        if stream.device.type!='cuda' or stream.device.index!=self.export['device_index'] or type(stream.cuda_stream)is not int or stream.cuda_stream<0:
            raise ValueError('existing matching CUDA execution stream required')
        for event in self.producer_events:stream.wait_event(event)
        self.stream=stream

    def install_metadata_guard(self,factory,position_tensor):
        """Install an actual pinned C++ checker after complete Python validation.

        Snapshot first, validate all existing metadata/capacity/aliases, then
        recheck the snapshot. Every later call still checks every field and the
        current mapping. Identical metadata retains the validated alias invariant.
        """
        self._require_live()
        if self._metadata_guard is not None:raise RuntimeError('metadata guard already installed')
        guard=factory(self.tensors,position_tensor)
        self._check_metadata(position_tensor)
        guard.check(self.tensors,position_tensor)
        self._metadata_guard=guard

    def _check_metadata(self,position_tensor):
        if self._metadata_guard is not None:
            self._metadata_guard.check(self.tensors,position_tensor)
            return
        current={name:inspect_tensor(name,t,self.bindings[name].writable) for name,t in self.tensors.items()}
        if current!=self.bindings:raise ValueError('native tensor storage changed before decode')
        b=inspect_tensor('position',position_tensor,True)
        if b.device_index!=self.export['device_index']:raise ValueError('cross-device position buffer')
        if b.shape!=(1,) or b.stride!=(1,) or b.dtype!='torch.int64':raise ValueError('original int64 position buffer required')
        validate_bindings(dict(self.bindings,position=b))

    def decode_step(self,token,position_tensor,compiled_step):
        """Execute one actual runtime decode; sampling stays with caller/nativepolicy.

        compiled_step consumes token, absolute position, position tensor and the
        waited stream; it must execute the actual compiled ONEPASS model and
        return logits. Caller then accepts the original-policy sampled token.
        Position buffer is an already-created int64
        tensor written by the admitted runtime, never created by this bridge.
        """
        self._require_live()
        if self.state!='ready' or not hasattr(self,'runtime') or self.stream is None:raise RuntimeError('runtime not bound/active or producer waits missing')
        if self.position>=MAX_CONTEXT or len(self.prompt)+len(self.generated)>=MAX_CONTEXT or len(self.generated)>=self.max_new_tokens or token!=self.generated[-1]:raise ValueError('decode token/position/cap mismatch')
        self._check_metadata(position_tensor)
        if not callable(compiled_step):raise ValueError('actual compiled model step required')
        self.state='awaiting_accept'
        try:return compiled_step(token,self.position,position_tensor,self.stream)
        except BaseException:
            self.cancel();raise

    def accept(self,token):
        self._require_live()
        if self.state!='awaiting_accept':raise RuntimeError('no pending actual decode')
        digest_tokens((token,))
        if len(self.prompt)+len(self.generated)>=MAX_CONTEXT:raise ValueError('combined context exhausted')
        for i,(start,end) in self.valid_ranges.items():
            if end!=self.position:raise RuntimeError('cache progression mismatch')
            self.valid_ranges[i]=(0 if self.layer_types[i]=='full_attention' else max(0,self.position-511),self.position+1)
        self.generated+=(token,);self.state='finished' if token in self.eos_ids or len(self.generated)>=self.max_new_tokens else 'ready'

    def suspend(self):
        self._require_live()
        if self.state!='ready':raise RuntimeError('cannot suspend active decode')
        self.suspended_digest=digest_tokens(self.prompt+self.generated);self.state='suspended'
        return self.suspended_digest

    def resume(self,epoch,tokens):
        self._require_live()
        if self.state!='suspended' or epoch!=self.epoch or digest_tokens(tuple(tokens))!=self.suspended_digest:
            raise ValueError('resumption epoch/history mismatch')
        self.state='ready'

    def prefix_reuse(self,tokens):
        self._require_live()
        if self.state not in ('ready','suspended') or tuple(tokens)!=self.prompt+self.generated:return None
        return {'epoch':self.epoch,'cached_tokens':self.position,'pending_token':self.generated[-1],'total_tokens':len(tokens)}

    def grow_tool_history(self,*args):
        raise NotImplementedError('new tool input/compaction requires fresh nativeprefill export and epoch')

    def cancel(self):
        self._require_live()
        try:
            if hasattr(self,'cancel_callback'):self.cancel_callback(self.epoch)
        finally:
            self.state='cancelled';self.tensors.clear();self.bindings.clear();self.export={};self.producer_events.clear()


def normalize_native_export(raw,identity,first_token_id,batch_size):
    """Normalize actual MP0 observer output without copying or changing tensors.

    Identity and first token must come from the real original native worker/reply.
    No default reference token, answer, generated output or verifier data exists.
    """
    if batch_size!=1 or (identity['tensor_parallel'],identity['pipeline_parallel'],identity['dtype'],identity['context_length'],identity['seed'])!=(1,1,'torch.bfloat16',32768,42):
        raise ValueError('original B1 native identity required')
    if identity['quantization'] is not None or identity['enforce_eager']:
        raise ValueError('original compiled native BF16 identity required')
    symbols=raw['symbols'];owners={i:dict(symbols[f'cache.{i}']) for i in range(15)}
    for cache in owners.values():
        cache['native_cache_shape']=cache['source_cache_shape']
        cache['native_cache_stride']=cache['source_cache_stride']
        cache['position']=raw['prompt_length']
    if tuple(raw['owner_ids'])!=tuple(range(15)):raise ValueError('native owner coverage')
    devices={cache['device_index'] for cache in owners.values()}
    if len(devices)!=1:raise ValueError('cross-device owner cache export')
    sha=raw['raw_metadata_sha256']
    if len(sha)!=64 or any(c not in '0123456789abcdef' for c in sha):raise ValueError('original native metadata SHA required')
    return {'uuid':identity['uuid'],'device_index':devices.pop(),'batch_size':1,
        'prompt_token_ids':raw['prompt_token_ids'],'prompt_length':raw['prompt_length'],
        'first_token_id':first_token_id,'owners':owners,
        'model_tensors':{name:t for name,t in symbols.items() if not name.startswith(('cache.','rope.'))},
        'rope':{kind:symbols['rope.'+kind] for kind in ('sliding_attention','full_attention')},
        'scalars_metadata_sha':sha,'released':False}
