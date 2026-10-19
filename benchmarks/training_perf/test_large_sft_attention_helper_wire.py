import pytest

from benchmarks.training_perf import large_sft_attention_helper_wire as m


def header(op,seq=0,start=0,end=1024,**kwargs):
    return (1,op,seq,kwargs.get('epoch',0),kwargs.get('doc',0),kwargs.get('index',41),kwargs.get('head',0),12288,start,end)


def test_field_shapes_tail_and_fixed_head_major_byte_contract():
    assert m.byte_count(m.shapes(header(m.BACKWARD)))==16*2**20
    assert m.byte_count(m.shapes(header(m.BACKWARD),True))==10*2**20
    assert m.byte_count(m.shapes(header(m.PRELOAD)))==2*2**20
    assert m.shapes(header(m.EOF,end=0))==()
    tail=(1,m.BACKWARD,0,0,0,47,1,32212,31744,32212)
    assert m.shapes(tail)==((1,8,468,512),(1,468,8,512))
    for bad in (header(m.PRELOAD,index=40),header(m.PRELOAD,head=3),header(m.PRELOAD,end=1000)):
        with pytest.raises(AssertionError):m.shapes(bad)


def test_lifetime_and_reverse_order_retire_then_EOF():
    ledger=m.Ledger(1);seq=0
    for start in range(0,12288,1024):
        ledger.accept(header(m.PRELOAD,seq,start,start+1024));seq+=1
    for start in reversed(range(0,12288,1024)):
        ledger.accept(header(m.BACKWARD,seq,start,start+1024));seq+=1
    assert ledger.maximum_frames==1 and not ledger.live
    with pytest.raises(AssertionError,match='replay'):ledger.accept(header(m.PRELOAD,seq))
    ledger.accept(header(m.EOF,seq,end=0));assert ledger.closed
    with pytest.raises(AssertionError):ledger.accept(header(m.EOF,seq+1,end=0))


def test_wrong_helper_stale_sequence_missing_prefix_and_early_EOF_fail():
    with pytest.raises(AssertionError):m.Ledger(6)
    ledger=m.Ledger(5)
    with pytest.raises(AssertionError):ledger.accept(header(m.PRELOAD))
    ledger.accept(header(m.PRELOAD,head=1))
    for bad in (header(m.PRELOAD,head=1),header(m.EOF,1,end=0,head=1),
                header(m.BACKWARD,1,11264,12288,head=1),header(m.PRELOAD,1,2048,3072,head=1)):
        with pytest.raises(AssertionError):ledger.accept(bad)
    ledger.accept(header(m.PRELOAD,1,1024,2048,head=1))


def test_at_most_four_doc_global_frames_and_epoch_never_rewinds():
    ledger=m.Ledger(1)
    for seq,(doc,index) in enumerate(((0,41),(0,47),(1,41),(1,47))):
        ledger.accept(header(m.PRELOAD,seq,doc=doc,index=index,epoch=1))
    assert ledger.maximum_frames==4
    with pytest.raises(AssertionError,match='Bounded'):ledger.accept(header(m.PRELOAD,4,doc=2,epoch=1))
    with pytest.raises(AssertionError):ledger.accept(header(m.PRELOAD,4,1024,2048,epoch=0))


@pytest.mark.parametrize('change',[dict(helpers=[1,6]),dict(worker_seconds=600)])
def test_probe_preserves_cost_and_GPU_admission_bounds(change):
    from benchmarks.training_perf import large_sft_twohelper_probe as probe
    plan=dict(owner=4,helpers=[1,5],GPU_UUIDs=['uuid']*6,
        cases=[[32140,'normal'],[32212,'normal'],[16384,'zero'],[16384,'outlier']],
        performance_totals=[32140,32212],repeats=2,worker_seconds=300,host_GiB=24,GPU_GiB=8,updates=0,
        prospective_saving_seconds_per_update=3.0)
    assert probe.validate_plan(plan) is plan
    with pytest.raises(AssertionError):probe.validate_plan({**plan,**change})
