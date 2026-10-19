from types import SimpleNamespace

import pytest

from benchmarks.training_perf import large_sft_bounded_MLP_cache as m
from benchmarks.training_perf import large_sft_bounded_mixed_stage as stage
from benchmarks.training_perf.large_sft_global_token_stream import Cursor


def test_actual_put_take_and_decoder_constructors_keep_original_code_and_bind_new_codec():
    codec=object()
    for function in (m.parent.Cache.put,m.parent.parent.Cache.take):
        cloned=m.clone(function,codec)
        assert cloned.__code__ is function.__code__ and cloned.__closure__==function.__closure__
        assert {k:v for k,v in cloned.__globals__.items() if k!='codec'}=={k:v for k,v in function.__globals__.items() if k!='codec'}
        assert cloned.__globals__['codec'] is codec
    assert stage.LocalLayer.__init__.__code__ is stage.parent.local.LocalLayer.__init__.__code__
    assert stage.LocalLayer.__init__.__globals__['cache'].Cache is m.Cache
    assert stage.Stage.__init__.__code__ is stage.parent.Stage.__init__.__code__
    assert stage.Stage.__init__.__globals__['local'].LocalLayer is stage.LocalLayer
    for name in ('reset','recycle','finish'):
        assert getattr(stage.Stage,name) is getattr(stage.parent.Stage,name)
    assert stage.Stage.__init__.__globals__['GlobalLayer'] is stage.parent.GlobalLayer


def setup(monkeypatch,overflow=False):
    calls=[]
    def begin(self,total):
        self.total=total;self.forward_cursor=Cursor(total);self.encoded={}
    monkeypatch.setattr(m.parent.Cache,'begin',begin)
    monkeypatch.setattr(m.parent.Cache,'finish',lambda self:None)
    monkeypatch.setattr(m.bounded.native,'encode',lambda torch,value:(object(),dict(shape=value.shape,values=value.numel(),header=1,escaped_blocks=4)))
    monkeypatch.setattr(m.bounded.native,'decode',lambda *args:calls.append('native_decode') or 'native')
    class Group:
        def __init__(self,torch,device):self.state='open';self.records=[];self.overflow=object();calls.append('group')
        def encode(self,value,capacity):
            assert self.state=='open';row=dict(group=self);self.records.append(row);calls.append(('bounded_encode',capacity));return object(),row
        def check(self):
            calls.append('check')
            if overflow:self.state='failed';raise RuntimeError('Lossless record escape capacity exceeded')
            self.state='passed'
    monkeypatch.setattr(m.bounded,'Group',Group)
    def decode(torch,packed,metadata):
        assert metadata['group'].state=='passed';calls.append('bounded_decode');return 'bounded'
    monkeypatch.setattr(m.bounded,'decode',decode)
    return calls


def cache(pool,torch,document):
    value=object.__new__(m.Cache);value.pool=pool;value.document=document
    value.torch=torch;value.device=object();value.group=None;value.compressed_GPU_MLP=True
    return value


def encode_all(value,total):
    rows=[]
    for start in range(0,total,1024):
        end=min(start+1024,total);value.forward_cursor.begin(start,end);value.forward_cursor.complete()
        n=(end-start)*48384
        payload=SimpleNamespace(shape=(n,),numel=lambda n=n:n)
        rows.append(value.encode_record(value.torch,payload))
    return rows


def test_six_documents_learn_once_then_defer_one_check_and_release_each_recycled_group(monkeypatch):
    calls=setup(monkeypatch);torch=object();pool=SimpleNamespace(lossless_capacities={})
    contexts=[cache(pool,torch,i) for i in range(3)]
    lengths=(32140,32101,32212,32142,32078,32157)
    for visit in range(3):
        for document,total in enumerate(lengths):
            value=contexts[document%3];value.document=document;value.begin(total)
            assert value.learning==(visit==0)
            rows=encode_all(value,total);group=value.group
            for packed,metadata in reversed(rows):
                assert value.decode_record(torch,packed,metadata)==('native' if visit==0 else 'bounded')
            value.finish()
            assert value.group is None and value.codec_proof['all_groups_and_flags_released']
            assert value.codec_proof['overflow_checks']==(0 if visit==0 else 1)
            if group is not None:assert not group.records and group.overflow is None
    assert set(pool.lossless_capacities)==set(range(6)) and all(len(rows)==32 for rows in pool.lossless_capacities.values())
    assert calls.count('native_decode')==192 and calls.count('bounded_decode')==384 and calls.count('check')==12


def test_overflow_stops_before_first_record_decode_and_never_relearns_capacity(monkeypatch):
    calls=setup(monkeypatch,overflow=True);torch=object();pool=SimpleNamespace(lossless_capacities={})
    value=cache(pool,torch,2);value.begin(32212);rows=encode_all(value,32212)
    for packed,metadata in reversed(rows):value.decode_record(torch,packed,metadata)
    value.finish();calls.clear();value.begin(32212);rows=encode_all(value,32212)
    with pytest.raises(RuntimeError,match='capacity exceeded'):value.decode_record(torch,*rows[-1])
    assert calls.count('check')==1 and not any(name in calls for name in ('native_decode','bounded_decode'))
    assert value.group.state=='failed' and not value.learning and value.codec_proof['record_decodes']==0


def test_incomplete_or_changed_native_capacity_geometry_is_rejected(monkeypatch):
    setup(monkeypatch);torch=object();pool=SimpleNamespace(lossless_capacities={0:{0:dict(values=1,shape=(1,),capacity=1)}})
    value=cache(pool,torch,0)
    with pytest.raises(AssertionError,match='Incomplete'):value.begin(32212)
    pool.lossless_capacities={};value=cache(pool,torch,0);value.begin(32212);rows=encode_all(value,32212)
    for packed,metadata in reversed(rows):value.decode_record(torch,packed,metadata)
    value.finish();value.begin(32140)
    with pytest.raises(AssertionError,match='shape changed'):encode_all(value,32140)
