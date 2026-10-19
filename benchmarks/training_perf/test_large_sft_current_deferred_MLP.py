from types import SimpleNamespace

import pytest

from benchmarks.training_perf import large_sft_current_deferred_MLP as candidate
from benchmarks.training_perf.large_sft_global_token_stream import Cursor

TOTALS=(32140,32101,32212,32142,32078,32157)


def setup(monkeypatch):
    calls=[];control=dict(overflow=False)
    torch=SimpleNamespace(int16=object(),equal=lambda a,b:a is b)
    class Value:
        def __init__(self,n):self.n=n;self.shape=(n,);self.device=object()
        def numel(self):return self.n
        def view(self,*args):return self
    class Packed:
        def __init__(self,size):self.size=size
        def numel(self):return self.size
    def encode(torch,value):
        calls.append('native_encode')
        n=value.numel();header=n*3//2+4*64
        return Packed(header+n//128*4),dict(shape=value.shape,values=n,header=header,escaped_blocks=4)
    class Group:
        def __init__(self,torch,device):self.state='open';self.records=[];self.overflow=object();calls.append('group')
        def encode(self,value,capacity):
            assert self.state=='open';n=value.numel();header=n*3//2+capacity*64
            row=dict(group=self,value=value,values=n,header=header,shape=value.shape,reserved_escape_blocks=capacity);self.records.append(row)
            calls.append('bounded_encode');return Packed(header+n//128*4),row
        def check(self):
            calls.append('check')
            if control['overflow']:self.state='failed';raise RuntimeError('Lossless record escape capacity exceeded')
            self.state='passed'
    def decode(torch,packed,meta):
        assert meta['group'].state=='passed';calls.append('warm_decode');return meta['value']
    class Cache:
        def __init__(self,pool,document):
            self.pool=pool;self.document=document;self.compressed_GPU_MLP=True;self.torch=torch;self.device=object();self.closed=True
        def begin(self,total):
            assert self.closed;self.total=total;self.closed=False;self.encodes=self.decodes=0
            self.forward_cursor=Cursor(total);self.encoded={}
        def put(self,start,value):
            self.forward_cursor.begin(start,min(start+1024,self.total));self.forward_cursor.complete()
            self.encoded[start]=candidate.runtime.native.encode(torch,value);self.encodes+=1
        def check(self,start):assert start in self.encoded
        def take(self,start):
            self.encoded.pop(start);self.decodes+=1;calls.append('take');return 'native_fields'
        def finish(self):
            assert not self.encoded;self.closed=True;calls.append('native_finish_before_pending_guard')
        def report(self):return dict(native_report=True)
    class Roots:
        def stream_check(self):calls.append('stream_check')
        def read_encoded(self,cache,start,names):
            packed,metadata=cache.encoded[start]
            if 'group' in metadata:assert metadata['group'].state=='passed'
            tokens=metadata['values']//48384;offset,count=(43008,5376) if names==['down'] else (0,43008)
            candidate.roots.sliced.validate(metadata,packed.numel(),offset*tokens,count*tokens)
            if 'group' in metadata:assert 'escaped_blocks' not in metadata
            calls.append(('field_decode',tuple(names)));return 'sliced_native_fields'
    monkeypatch.setattr(candidate.roots.cache,'Cache',Cache)
    monkeypatch.setattr(candidate.roots,'Roots',Roots);monkeypatch.setattr(candidate.roots,'BOUND',True)
    monkeypatch.setattr(candidate.runtime.native,'encode',encode)
    monkeypatch.setattr(candidate.runtime,'Group',Group);monkeypatch.setattr(candidate.runtime,'decode',decode)
    return SimpleNamespace(calls=calls,control=control,Cache=Cache,Roots=Roots,Value=Value,torch=torch)


def forward(value,fakes,total):
    value.begin(total)
    for start in range(0,total,1024):value.put(start,fakes.Value(min(1024,total-start)*48384))


def backward(value,fakes,total):
    root=fakes.Roots()
    for start in reversed(range(0,total,1024)):
        assert root.read_encoded(value,start,['down'])=='sliced_native_fields'
        assert root.read_encoded(value,start,['gate','up'])=='sliced_native_fields'
        assert value.take(start)=='native_fields'
    group=value.group;value.finish()
    if group is not None:assert group.overflow is None and not group.records


def test_six_docs_recycle_native_caps_then_seal_before_any_partial_field_and_release(monkeypatch):
    f=setup(monkeypatch);pool=SimpleNamespace();values=[f.Cache(pool,i) for i in range(3)]
    with candidate.binding() as proof:
        for repetition in range(3):
            for doc,total in enumerate(TOTALS):
                value=values[doc%3];value.document=doc;forward(value,f,total)
                assert value.learning==(repetition==0)
                backward(value,f,total)
                report=value.report()['bounded_lossless_codec']
                assert report['all_groups_and_flags_released'] and report['record_encodes']==report['record_decodes']==32
                assert report['overflow_checks']==(0 if repetition==0 else 1)
    assert proof['restored'] and proof['all_groups_and_flags_released']
    assert proof['cache_visits']==proof['finished_cache_visits']==18
    assert proof['native_warm_encodes']==192 and proof['deferred_encodes']==384 and proof['overflow_checks']==12
    assert proof['warm_full_record_word_checks']==7 and len(proof['warmed_record_values'])==7
    assert f.calls.count('native_encode')==192 and f.calls.count('warm_decode')==7
    assert set(pool.lossless_capacities)==set(range(6))


def test_overflow_and_incomplete_forward_stop_before_any_field_decode_and_restore(monkeypatch):
    f=setup(monkeypatch);value=f.Cache(SimpleNamespace(),0)
    saved={name:getattr(f.Cache,name) for name in ('begin','put','take','finish','report')};read=f.Roots.read_encoded;encode=candidate.runtime.native.encode
    with pytest.raises(RuntimeError,match='capacity exceeded'):
        with candidate.binding():
            forward(value,f,32212);backward(value,f,32212)
            value.begin(32212);value.put(0,f.Value(1024*48384));root=f.Roots()
            before=sum(isinstance(x,tuple) for x in f.calls)
            with pytest.raises(AssertionError):root.read_encoded(value,0,['down'])
            assert sum(isinstance(x,tuple) for x in f.calls)==before
            for start in range(1024,32212,1024):value.put(start,f.Value(min(1024,32212-start)*48384))
            f.control['overflow']=True
            root.read_encoded(value,31744,['down'])
    assert candidate.ACTIVE is None and f.Roots.read_encoded is read and candidate.runtime.native.encode is encode
    assert all(getattr(f.Cache,name) is function for name,function in saved.items())
    assert sum(isinstance(x,tuple) for x in f.calls)==before


def test_unwarmed_N_is_rejected_before_launching_measured_encoder(monkeypatch):
    f=setup(monkeypatch);value=f.Cache(SimpleNamespace(),0)
    with pytest.raises(AssertionError,match='not compiled'):
        with candidate.binding():
            forward(value,f,32212);backward(value,f,32212)
            value.begin(32140)
            for start in range(0,31744,1024):value.put(start,f.Value(1024*48384))
            count=f.calls.count('bounded_encode')
            try:value.put(31744,f.Value(396*48384))
            finally:assert f.calls.count('bounded_encode')==count


def test_binding_requires_root_context_and_rejects_nesting(monkeypatch):
    f=setup(monkeypatch);monkeypatch.setattr(candidate.roots,'BOUND',False)
    with pytest.raises(AssertionError):
        with candidate.binding():pass
    monkeypatch.setattr(candidate.roots,'BOUND',True)
    with candidate.binding() as proof:
        with pytest.raises(AssertionError):
            with candidate.binding():pass
    assert proof['restored'] and candidate.ACTIVE is None


def test_real_root_copy_stream_binding_composes_and_restores_without_CUDA():
    import torch
    from benchmarks.training_perf import large_sft_root_anchor_copy_stream_cache as anchors
    cls=candidate.roots.cache.Cache;before={name:getattr(cls,name) for name in ('begin','put','take','finish','report')}
    initialized=torch.cuda.is_initialized()
    with anchors.binding(debug=False):
        root_put=cls.put
        with candidate.binding() as proof:
            assert cls.put is not root_put and candidate.roots.BOUND
        assert cls.put is root_put and proof['restored']
    assert all(getattr(cls,name) is function for name,function in before.items())
    assert not candidate.roots.BOUND and torch.cuda.is_initialized()==initialized


def test_real_slice_layout_validates_capacity_only_after_sealed_exact_record():
    validate=candidate.roots.sliced.validate
    group=SimpleNamespace(state='open',records=[])
    metadata=dict(values=1024,header=1536+2*64,reserved_escape_blocks=2,group=group)
    group.records.append(metadata)
    with pytest.raises(AssertionError,match='Seal the exact'):candidate.validate_slice(validate,metadata,1696,896,128)
    group.state='passed';candidate.validate_slice(validate,metadata,1696,896,128)
    assert 'escaped_blocks' not in metadata
    with pytest.raises(AssertionError):candidate.validate_slice(validate,dict(metadata),1696,896,128)
    for change in (dict(header=1536),dict(reserved_escape_blocks=9)):
        bad={**metadata,**change};group.records.append(bad)
        with pytest.raises(AssertionError):candidate.validate_slice(validate,bad,1696,896,128)
    for size,offset,count in ((1697,896,128),(1696,1024,128),(1696,1,128)):
        with pytest.raises(AssertionError):candidate.validate_slice(validate,metadata,size,offset,count)
    group.state='failed'
    with pytest.raises(AssertionError):candidate.validate_slice(validate,metadata,1696,896,128)
