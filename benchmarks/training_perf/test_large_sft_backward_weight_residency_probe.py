import json
import weakref

import pytest

from benchmarks.training_perf import large_sft_backward_weight_residency_probe as probe


def test_inventory_counts_prepared_groups_once_and_survives_plan_JSON():
    groups=[['q','k','v'],['gate','up']]+[[f'stem{i}'] for i in range(8)]
    captures=[]
    for group in groups:
        for i,stem in enumerate(group):
            captures.append(dict(spec=dict(path='checkpoint',stem=stem,shape=[64,64],
                group_stems=group,group_shape=[64*len(group),64],output_slice=[i*64,(i+1)*64])))
    result=probe.inventory(captures)
    assert result==json.loads(json.dumps(result))
    assert result['dense_bytes']==13*64*64*2 and result['prepared_bytes']==13*64*64*9//16


def test_rotation_keeps_all_weights_between_repeated_cases_and_measures_guards(monkeypatch):
    calls=[];clock=[0.]
    class Event:
        def record(self):self.time=clock[0]
        def synchronize(self):calls.append('joined')
        def elapsed_time(self,other):return (other.time-self.time)*1000
    class Cache:
        def decode(self,spec):calls.append(('resident',spec));clock[0]+=.02;return spec
        def matmul(self,torch,incoming,weight,spec):calls.append(('VJP',spec));clock[0]+=.03
    def native(cache,spec):calls.append(('native',spec));clock[0]+=.07;return spec
    monkeypatch.setattr(probe.candidate.parent.Cache,'decode',native)
    for resident in (False,True):
        calls.clear();clock[0]=0.
        r=probe.measure(None,Cache(),[(i,None) for i in range(13)],resident=resident,sweeps=2,events=[Event() for _ in range(27)])
        assert calls[-1]=='joined'
        assert [spec for name,spec in calls[:-1] if name=='VJP']==list(range(13))*2
        assert len([c for c in calls[:-1] if c[0]==('resident' if resident else 'native')])==26
        assert r['per_case_seconds']==pytest.approx([.05 if resident else .1]*13)
        assert r['total_CUDA_seconds']==pytest.approx(26*(.05 if resident else .1))


def test_descriptor_normalization_only_accepts_retained_checkpoint_identity():
    spec=dict(path='checkpoint',shape=[64,64],group_stems=['q'],group_shape=[64,64],output_slice=[0,64],checkpoint_stat=[1,2,3,4],stem='q',layer=0)
    capture=dict(spec=spec);checkpoint=dict(path='checkpoint',stat=[7,2,3,4])
    row=probe.canonical_spec(capture,checkpoint)
    assert row['checkpoint_stat']==(7,2,3,4) and row['shape']==(64,64)
    assert capture['spec'] is spec and spec['checkpoint_stat']==[1,2,3,4]
    with pytest.raises(AssertionError):probe.canonical_spec(capture,dict(path='checkpoint',stat=[7,8,3,4]))


def test_native_temporary_weight_retires_before_the_next_decode(monkeypatch):
    previous=[]
    class Weight:pass
    class Event:
        def record(self):pass
        def synchronize(self):pass
        def elapsed_time(self,other):return 1.
    class Cache:
        def matmul(self,*args):return None
    def decode(cache,spec):
        assert not previous or previous[-1]() is None,'Prior native temporary survived into the next allocation'
        weight=Weight();previous.append(weakref.ref(weight));return weight
    monkeypatch.setattr(probe.candidate.parent.Cache,'decode',decode)
    probe.measure(None,Cache(),[(0,None),(1,None)],resident=False,sweeps=2,events=[Event() for _ in range(5)])
    assert len(previous)==4 and all(ref() is None for ref in previous)
