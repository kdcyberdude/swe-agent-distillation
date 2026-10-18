"""Prepared-only owner prototype; raw retirement waits for native preparation.

Keep original descriptor/checkpoint guards, prepared tensor identities, native
forward and current BF16 VJP GEMMs. This module needs its decoder cost proof
and a separate actual CUDA owner/lifetime/gradient gate before model use.
"""
from contextlib import contextmanager
import inspect

try:
    from . import large_sft_stage_prepared as parent
    from . import large_sft_marlin_weight_decode_v2 as decoder
    from . import large_sft_bf16_vjp as vjp
except ImportError:
    import large_sft_stage_prepared as parent
    import large_sft_marlin_weight_decode_v2 as decoder
    import large_sft_bf16_vjp as vjp

FAILED=[]


class Cache(parent.Cache):
    def __init__(self,owner,layers,cap_bytes,rank):
        super().__init__(owner,layers,cap_bytes)
        assert rank in range(6) and not owner.raw_items and owner.raw_bytes==0
        self.shapes=dict(owner.shapes);self.stream=owner.torch.cuda.current_stream(owner.device).cuda_stream
        self.indices=decoder.tables(owner.torch,owner.device)
        self.index_stamps=tuple(parent.identity(t) for t in self.indices)
        self.retired_raw_bytes=self.retirements=self.decodes=0
        self.stats=dict(rank=rank,fast_calls=0,native_calls=0,restored=False,
            input_dtype='original_BF16',accumulator_dtype='FP32',tile=[64,128,32])

    def check(self,spec):
        assert not self.closed and not self.failed and self.owner.active and self.owner.generation==self.generation
        assert self.owner.native._native_prepared is self
        self.owner.validate(spec)
        assert spec['layer'] in self.layers and self.owner.device.index==self.owner.torch.cuda.current_device()
        assert self.owner.torch.cuda.current_stream(self.owner.device).cuda_stream==self.stream
        assert not self.owner.native._CPU_CACHE
        n,k=spec['shape'];gn,gk=spec['group_shape'];first,last=spec['output_slice'];offset=0;members=[]
        for stem in spec['group_stems']:
            shape_key=spec['path'],stem
            assert self.owner.shapes[shape_key]==self.shapes[shape_key]
            rows,columns=self.shapes[shape_key];assert rows%64==0 and columns==k
            members.append((stem,offset,offset+rows));offset+=rows
        assert offset==gn and gk==k and n%64==0 and k>32 and k%32==0
        assert last-first==n and (spec['stem'],first,last) in members
        return spec['path'],spec['group_stems'],spec['group_shape']

    def __call__(self,spec,device):
        key=self.check(spec);assert device==self.owner.device
        if key in self.values:
            result,stamps=self.values[key]
            assert tuple(parent.identity(t) for t in result)==stamps,'Retained prepared tensor mutated'
            assert not self.owner.raw_items and self.owner.raw_bytes==0
            self.hits+=1;return result
        assert not self.owner.raw_items and self.owner.raw_bytes==0
        n,k=spec['group_shape'];expected=n*k*9//16
        assert self.bytes+expected<=self.cap,'Stage prepared-byte cap before allocation'
        result=self.original(spec,device)
        assert sum(t.numel()*t.element_size() for t in result)==expected
        self.values[key]=result,tuple(parent.identity(t) for t in result);self.bytes+=expected;self.misses+=1
        keys={(spec['path'],stem) for stem in spec['group_stems']}
        assert set(self.owner.raw_items)==keys
        raw_bytes=0;prepared_pointers={t.data_ptr() for t in result}
        for values,stamps in self.owner.raw_items.values():
            assert tuple(parent.identity(t) for t in values)==stamps
            assert all(t.data_ptr() not in prepared_pointers for t in values),'Raw/prepared alias cannot retire'
            raw_bytes+=sum(t.numel()*t.element_size() for t in values)
        assert self.owner.raw_bytes==raw_bytes
        # Cold preparation only. All raw consumers used this same stream.
        # Failed joins retain both raw and prepared storage through binding.
        self.owner.torch.cuda.current_stream(device).synchronize()
        self.owner.raw_items.clear();self.owner.raw_bytes=0
        self.retired_raw_bytes+=raw_bytes;self.retirements+=1
        return result

    def decode(self,spec):
        result=self(spec,self.owner.device)
        assert tuple(parent.identity(t) for t in self.indices)==self.index_stamps
        first,last=spec['output_slice'];n,k=spec['shape'];gn,_=spec['group_shape']
        assert last-first==n
        weight=decoder.decode(*result,self.indices,n=n,k=k,group_n=gn,offset=first)
        self.decodes+=1;return weight

    def matmul(self,torch,incoming,weight,spec):
        if self.stats['rank'] in (2,3,4) and vjp.selected(spec,incoming.shape[0]):
            self.stats['fast_calls']+=1
            return vjp.mm.matmul(torch,incoming,weight,None,tile=(64,128,32))
        self.stats['native_calls']+=1;return incoming.matmul(weight)

    def report(self):
        return {**super().report(),
            'raw_retired_after_current_stream_join_bytes':self.retired_raw_bytes,'cold_group_retirements':self.retirements,
            'current_raw_bytes':self.owner.raw_bytes,'prepared_only_decodes':self.decodes,'VJP':dict(self.stats),
            'stream':self.stream,'tables_retired':self.indices is None}


def replacement(policy,cache):
    function=inspect.getclosurevars(policy.text_model.layers[-1].mlp.down_proj.forward).nonlocals['function']
    assert inspect.getclosurevars(function.forward).nonlocals['owner'] is cache.owner
    original=function.__dict__['backward']
    native=vjp.base.load(vjp.base.RESEARCH/'sft31-current-packed-frozen-owner-resume-20261009-owner-v1.py','resident_original_owner')
    source=inspect.getsource(native.owner_function);assert inspect.getsource(original.__func__) in source
    before='            q, scales = owner.raw(ctx.spec, ctx.spec["stem"])\n            weight = owner.decode_weight(q, scales)'
    after='            weight = _resident_decode(ctx.spec)'
    assert source.count(before)==source.count(vjp.BEFORE)==1
    changed=source.replace(before,after,1).replace(vjp.BEFORE,vjp.AFTER,1)
    assert changed.replace(vjp.AFTER,vjp.BEFORE,1).replace(after,before,1)==source
    scope={**vars(native),'_resident_decode':cache.decode,'_matmul':cache.matmul}
    exec(compile(changed,__file__+':same_owner_forward_and_VJP_with_prepared_weight_access','exec'),scope)
    sibling=scope['owner_function'](cache.owner)
    return function,original,sibling.__dict__['backward']


@contextmanager
def binding(policy,owner,layers,cap_bytes,*,rank,operation):
    assert vjp.base.sha(operation['path'])==operation['sha256']
    proof=vjp.base.read(operation['path'])
    assert proof['native_CUDA_repack_and_BF16_word_semantics_passed'] and proof['all_decode_cost_gates_passed']
    job=proof['job'];assert vjp.base.sha(job['path'])==job['sha256']
    assert vjp.base.read(job['path'])['source_sha256'][decoder.__file__]==vjp.base.sha(decoder.__file__)
    cache=Cache(owner,layers,cap_bytes,rank);function,original,changed=replacement(policy,cache)
    owner.native._native_prepared=cache;function.backward=changed
    try:
        yield cache
        assert owner.torch.cuda.current_stream(owner.device).cuda_stream==cache.stream
        owner.torch.cuda.current_stream(owner.device).synchronize()
        assert owner.native._native_prepared is cache and function.__dict__['backward'] is changed
        assert not owner.raw_items and owner.raw_bytes==0
        function.backward=original;owner.native._native_prepared=cache.original
        cache.values.clear();cache.bytes=0;cache.indices=None;cache.closed=True;cache.stats['restored']=True
    except BaseException:
        cache.failed=True;FAILED.append(cache);raise
