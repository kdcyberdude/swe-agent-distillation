"""CPU tests of projection and fail-closed receipt admission."""
import copy
import pytest
from benchmarks.training_perf import large_sft_joined_oracle_admission as gate


def cases(candidate):
    return {kind:dict(medians={'native':{'forward':.4,'vjp':1.2},'candidate':{'forward':.1,'vjp':candidate}}) for kind in ('local','global')}


def test_projection_uses_replay_and_preserves_other_step_time():
    report=gate.projection(cases(.7),cases(.7))
    assert report['GPU2_attention_saving_seconds']==pytest.approx(66)
    assert report['projected_step_seconds']==pytest.approx(223.857-66)
    assert report['projected_whole_step_MFU_pct']>15
    assert report['GPU5_replay_inclusive_speedups']['local']>1


@pytest.mark.parametrize('candidate',[1.1,2.])
def test_projection_rejects_insufficient_gain(candidate):
    assert not gate.projection(cases(candidate),cases(candidate))['admitted']


def long_receipt():
    rows=[]
    for arm in ('native','candidate'):
        for phase in ('forward','vjp'):
            for suffix,count in [('warmup',1),('timed',2)]:
                rows += [dict(label=arm+'_'+phase+'_'+suffix,cuda_seconds=.1,peak_reserved_bytes=1024)]*count
    item=dict(kind='local',length=32212,phases=rows,medians={'native':{'forward':.2,'vjp':1.},'candidate':{'forward':.1,'vjp':.8}})
    return dict(mode='long',source_identities={'same':1},cases=[item,dict(copy.deepcopy(item),kind='global')])


def test_closed_same_source_full_length_receipt_required():
    closure=dict(label='sft15-joined-long-gpu2-v2',exit_code=0,reason='completed',timed_out=False,finished_utc='done')
    assert gate.validate_long(long_receipt(),closure,{'same':1},2)
    bad=long_receipt();bad['cases'][0]['length']=1924
    with pytest.raises(ValueError):gate.validate_long(bad,closure,{'same':1},2)
    with pytest.raises(ValueError):gate.validate_long(long_receipt(),dict(closure,exit_code=1),{'same':1},2)
    with pytest.raises(ValueError):gate.validate_long(long_receipt(),closure,{'different':1},2)
    bad=long_receipt();bad['cases'][0]['phases'].pop()
    with pytest.raises(ValueError):gate.validate_long(bad,closure,{'same':1},2)
