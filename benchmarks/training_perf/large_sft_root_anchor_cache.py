"""Opt-in stride3 root anchors with live, reusable O/down field borrows.

Preserve the original slot, document, codec and decoder arithmetic. Every host
read is queued on its owning pool stream. Derived roots use the exact screened
epilogue. This backend needs actual decoder/gradient/memory/performance proofs.
"""
from contextlib import contextmanager
import hashlib
import inspect
import textwrap

try:
    from . import large_sft_shared_mixed_stage as mixed
    from . import large_sft_root_replay as epilogue
    from . import large_sft_lossless_slice as sliced
except ImportError:
    import large_sft_shared_mixed_stage as mixed
    import large_sft_root_replay as epilogue
    import large_sft_lossless_slice as sliced

local=mixed.local;cache=local.cache;values=cache.values
BUILD=None
INDEX=None
BOUND=False


def host_fields(first,index,GPU_MLP):
    fields=values.ROOT if GPU_MLP else values.FIELDS
    return tuple(row for row in fields if row[0]!='root' or (index-first)%3==0)


def ranges(fields,names,tokens):
    """Coalesce only adjacent missing fields; offsets use actual tail length."""
    assert tokens>0 and len(set(names))==len(names) and set(names)<={n for n,_ in fields}
    result=[];offset=0
    for name,width in fields:
        size=width*tokens
        if name in names:
            if result and result[-1]['end']==offset:result[-1]['fields'].append((name,offset,size));result[-1]['end']+=size
            else:result.append(dict(start=offset,end=offset+size,fields=[(name,offset,size)]))
        offset+=size
    return result


def digest(torch,tensor):
    return hashlib.sha256(tensor.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()


class Roots:
    def __init__(self,torch,policy,indices,debug):
        assert indices and indices==list(range(indices[0],indices[-1]+1))
        self.torch,self.indices,self.debug=torch,list(indices),debug
        self.modules={i:policy.text_model.layers[i] for i in indices};self.caches={}
        self.data={};self.roots={};self.expected={};self.checked=set()
        self.copied={};self.reconstructed=self.checked_count=self.stored_hashes=0
        self.debug_D2H_bytes=self.logical_peak=0

    def register(self,index,state):
        assert index in self.indices and index not in self.caches
        if not self.caches:
            self.device=state.device;self.stream=self.torch.cuda.current_stream(self.device).cuda_stream
        assert state.device==self.device
        self.caches[index]=state

    def stream_check(self):
        assert self.torch.cuda.current_stream(self.device).cuda_stream==self.stream,'Root borrows require one compute stream'

    def size(self,start,state):return min(1024,state.total-start)

    def observe(self):
        rows=list(self.data.values())+list(self.roots.values())
        self.logical_peak=max(self.logical_peak,sum(r['value'].numel()*r['value'].element_size() for r in rows))

    def row(self,value,ready=None):return dict(value=value,version=value._version,ready=ready)

    def join(self,row):
        value=row['value'];assert value._version==row['version'],'Borrowed device field mutated'
        current=self.torch.cuda.current_stream(self.device)
        if row['ready'] is not None:current.wait_event(row['ready'])
        value.record_stream(current)
        return value

    def read_host(self,state,start,names):
        self.stream_check();tokens=self.size(start,state);source=state.check(start)
        for group in ranges(state.host_fields,names,tokens):
            with self.torch.cuda.stream(state.stream):
                payload=source[group['start']:group['end']].to(self.device,non_blocking=True)
                state.pool.read_enqueued(state.leases[start],state.stream)
                ready=self.torch.cuda.Event();ready.record(state.stream)
            for name,offset,size in group['fields']:
                key=state.root_index,start,name;assert key not in self.data
                value=payload[offset-group['start']:offset-group['start']+size].view(1,tokens,size//tokens)
                self.data[key]=self.row(value,ready)
                self.copied[name]=self.copied.get(name,0)+size*2
            self.observe()

    def read_encoded(self,state,start,names):
        self.stream_check();state.check(start)
        packed,metadata=state.encoded[start];packed.record_stream(self.torch.cuda.current_stream(self.device))
        tokens=self.size(start,state)
        for group in ranges(values.MLP,names,tokens):
            payload=sliced.decode(self.torch,packed,metadata,group['start'],group['end']-group['start'])
            state.root_decode_launches+=1
            for name,offset,size in group['fields']:
                key=state.root_index,start,name;assert key not in self.data
                self.data[key]=self.row(payload[offset-group['start']:offset-group['start']+size].view(1,tokens,size//tokens))
            self.observe()

    def field(self,index,start,name):
        state=self.caches[index];state.check(start);key=index,start,name
        if key not in self.data:
            if name in dict(state.host_fields):self.read_host(state,start,[name])
            else:
                assert name in dict(values.MLP) and state.compressed_GPU_MLP
                self.read_encoded(state,start,[name])
        return self.join(self.data[key])

    def verify(self,index,start,value):
        key=index,start
        if self.debug and key not in self.checked:
            assert digest(self.torch,value)==self.expected[key],(index,start,'Reconstructed root differs from actual forward input')
            self.debug_D2H_bytes+=value.numel()*2;self.checked.add(key);self.checked_count+=1

    def root(self,index,start):
        self.stream_check();state=self.caches[index];state.check(start);key=index,start
        if key in self.roots:return self.join(self.roots[key])
        anchor=self.indices[0]+((index-self.indices[0])//3)*3
        root=self.field(anchor,start,'root');self.verify(anchor,start,root)
        for previous in range(anchor,index):
            key=previous+1,start
            assert self.caches[previous].document==state.document,'Root source belongs to another document'
            if key in self.roots:root=self.join(self.roots[key]);continue
            O=self.field(previous,start,'O');down=self.field(previous,start,'down')
            with self.torch.no_grad():root=epilogue.replay(self.torch,self.modules[previous],root,O,down)
            self.verify(previous+1,start,root);self.roots[key]=self.row(root)
            self.reconstructed+=1;self.observe()
        return root

    def prepare(self,state,start):
        state.check(start);root=self.root(state.root_index,start)
        missing=[name for name,_ in state.host_fields if (state.root_index,start,name) not in self.data]
        self.read_host(state,start,missing)
        if state.compressed_GPU_MLP:
            missing=[name for name,_ in values.MLP if (state.root_index,start,name) not in self.data]
            self.read_encoded(state,start,missing)
        fields={name:self.join(self.data[state.root_index,start,name]) for name,_ in state.host_fields if name!='root'}
        fields['root']=root
        if state.compressed_GPU_MLP:
            fields.update({name:self.join(self.data[state.root_index,start,name]) for name,_ in values.MLP})
        assert set(fields)=={name for name,_ in values.FIELDS}
        return fields

    def retire(self,state,start):
        key=state.root_index,start
        if self.debug:
            assert key in self.checked;self.checked.remove(key);del self.expected[key]
        self.roots.pop(key,None)
        for name,_ in values.FIELDS:self.data.pop((*key,name),None)

    def report(self):
        assert not self.data and not self.roots and not self.expected and not self.checked
        return dict(stride=3,anchors=list(range(self.indices[0],self.indices[-1]+1,3)),
            all_owners_closed=True,root_byte_hash_checks=self.checked_count,stored_forward_root_hashes=self.stored_hashes,
            reconstructed_epilogues=self.reconstructed,actual_host_H2D_bytes_by_field=dict(self.copied),
            logical_borrow_and_root_peak_bytes=self.logical_peak,debug_root_D2H_bytes=self.debug_D2H_bytes,
            debug_hashes_preclude_performance_claim=self.debug,
            scope='Cumulative per context; logical bytes exclude current autograd fields and allocator lag; real allocator meter remains required.')


def constructor(original):
    source=textwrap.dedent(inspect.getsource(original))
    before='self.host_fields=values.ROOT if GPU_MLP else values.FIELDS'
    after='self.host_fields=host_fields(self.root_plan.indices[0],self.root_index,GPU_MLP)'
    assert source.count(before)==1
    changed=source.replace(before,after,1);assert changed.replace(after,before,1)==source
    namespace={**original.__globals__,'host_fields':host_fields}
    exec(compile(changed,__file__+':only_host_root_layout','exec'),namespace)
    return namespace['__init__']


@contextmanager
def binding(*,debug=True):
    global BUILD,INDEX,BOUND
    assert not BOUND and BUILD is None and INDEX is None;BOUND=True
    original_init=cache.Cache.__init__;initialize=constructor(original_init)
    original_put=cache.Cache.put;original_report=cache.Cache.report
    original_stage_init=mixed.Stage.__init__;original_stage_finish=mixed.Stage.finish
    original_local_finish=local.LocalLayer.finish
    plans=[];patches=[];proof=dict(restored=False,debug_hashes=debug)
    def patch(obj,name,replacement):
        patches.append((obj,name,name in vars(obj),getattr(obj,name)));setattr(obj,name,replacement)
    def stage_init(self,torch,policy,indices,*args,**kwargs):
        global BUILD
        assert BUILD is None;roots=Roots(torch,policy,indices,debug);BUILD=roots
        try:original_stage_init(self,torch,policy,indices,*args,**kwargs)
        finally:BUILD=None
        assert set(roots.caches)==set(indices);self.root_anchors=roots;plans.append(roots)
    def pool(torch,device,pools,index,GPU_MLP,count):
        assert BUILD is not None and 32<=count<=40
        fields=host_fields(BUILD.indices[0],index,GPU_MLP);elements=1024*sum(w for _,w in fields)
        if index not in pools:
            raw=torch.empty(count*elements,dtype=torch.bfloat16,pin_memory=True)
            views=local.ownership.independent_views(torch,raw.untyped_storage(),elements,count)
            pools[index]=local.ownership.Slots(views,torch.cuda.Stream(device=device))
        assert len(pools[index].values)==count and all(v.numel()==elements for v in pools[index].values)
    def select(torch,device,pools,index,GPU_MLP):
        global INDEX
        assert BUILD is not None and INDEX is None and index in pools
        fields=host_fields(BUILD.indices[0],index,GPU_MLP);elements=1024*sum(w for _,w in fields)
        assert all(v.numel()==elements for v in pools[index].values);INDEX=index
        return pools[index]
    def cache_init(self,*args,**kwargs):
        global INDEX
        assert BUILD is not None and INDEX is not None
        self.root_plan,self.root_index=BUILD,INDEX;INDEX=None
        initialize(self,*args,**kwargs);self.root_decode_launches=0
        BUILD.register(self.root_index,self)
    def put(self,start,fields):
        if debug:
            key=self.root_index,start;assert key not in self.root_plan.expected
            self.root_plan.expected[key]=digest(self.torch,fields['root'])
            self.root_plan.stored_hashes+=1;self.root_plan.debug_D2H_bytes+=fields['root'].numel()*2
        return original_put(self,start,fields)
    def prefetch(self,start):
        self.forward_cursor.finish();assert not self.closed and self.pending is None
        end=min(start+1024,self.total);self.backward_cursor.begin(start,end)
        try:
            fields=self.root_plan.prepare(self,start)
            with self.torch.cuda.stream(self.stream):ready=self.torch.cuda.Event();ready.record(self.stream)
            self.events.append(ready);self.pending=(start,end,fields,ready);self.prefetches+=1
        except BaseException:self.backward_cursor.failed=True;raise
    def take(self,start):
        assert self.pending is not None and self.pending[0]==start
        _,_,fields,ready=self.pending;self.torch.cuda.current_stream(self.device).wait_event(ready)
        self.pending=None;self.takes+=1;self.backward_cursor.complete()
        if self.compressed_GPU_MLP:
            packed,_=self.encoded.pop(start);packed.record_stream(self.torch.cuda.current_stream(self.device))
            self.bytes-=packed.numel();self.decodes+=1
        self.root_plan.retire(self,start);self.pool.retire(self.leases[start]);del self.leases[start]
        return fields
    def root_source(self,start):return self.root_plan.root(self.root_index,start)
    def root_read(self,start):
        self.check(start);self.root_reads+=1
    def report(self):
        return {**original_report(self),'host_root_anchor':'root' in dict(self.host_fields),
            'stored_host_fields':[n for n,_ in self.host_fields],'root_anchor_stride':3,
            'integer_MLP_field_decode_launches':self.root_decode_launches,
            'MLP_codec_decode_counter_scope':'Completed logical records; partial-field launch count reported separately'}
    def finish(self):
        result=original_stage_finish(self);result['root_anchor_cache']=self.root_anchors.report();return result
    def local_finish(self):
        result=original_local_finish(self);row=result['native_QKV_lookahead']
        row['extra_root_logical_read_bytes']=row.pop('extra_root_H2D_bytes')
        row['actual_root_H2D_accounted_by_anchor_cache']=True
        return result
    try:
        for obj,name,fn in ((mixed.Stage,'__init__',stage_init),(mixed,'host_pool',pool),(local,'select_pool',select),
            (cache.Cache,'__init__',cache_init),(cache.Cache,'put',put),(cache.Cache,'prefetch',prefetch),
            (cache.Cache,'take',take),(cache.Cache,'root_source',root_source),(cache.Cache,'root_read_enqueued',root_read),
            (cache.Cache,'report',report),(mixed.Stage,'finish',finish),(local.LocalLayer,'finish',local_finish)):
            patch(obj,name,fn)
        yield proof
        proof['contexts']=[p.report() for p in plans]
    finally:
        for obj,name,owned,old in reversed(patches):
            if owned:setattr(obj,name,old)
            else:delattr(obj,name)
        BUILD=INDEX=None;BOUND=False;proof['restored']=True
