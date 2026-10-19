import pytest

from benchmarks.training_perf import large_sft_overlap_interval_work as m
from benchmarks.training_perf.large_sft_token_pipeline_schedule import STAGES
from benchmarks.training_perf.test_large_sft_token_useful_work import spec


def sample(key,repetition,first,last):
    return {**dict(zip(m.FIELDS,key)), 'repetition':repetition,
        'enqueue_before_monotonic_seconds':first,'completion_observed_monotonic_seconds':last}


def test_fine_layer_and_head_operations_conserve_native_work_and_each_rank_has_its_original_owner():
    examples=[dict(input_ids=[0]*total,loss_start=total-targets) for total,targets in zip(m.TOKENS,[338]*5+[337])]
    operations=m.native_operations(spec(),examples,STAGES)
    assert len(operations)==23046 and sum(operations.values())==29661715347275776
    assert all(next(rank for rank,first,last in STAGES if first<=layer<last)==key[0]
        for key in operations for layer in [min(key[1],59)])
    for doc,total in enumerate(m.TOKENS):
        assert (5,60,doc,'head',0,total) in operations
        assert (2,0,doc,'backward',31744,total) in operations
    with pytest.raises(AssertionError):m.native_operations(spec(),examples,[(0,0,60)]*6)


def test_only_whole_operations_inside_conservative_bounds_receive_window_credit():
    a=(0,0,0,'forward',0,1024);b=(0,0,0,'backward',0,1024)
    operations={a:100,b:200};rows=m.checked_bounds(operations,[sample(a,1,59.9,60.1),sample(b,1,60.2,60.8)])
    assert m.credit(operations,rows,0,60)['useful_FLOPs']==0
    window=m.credit(operations,rows,60,120)
    assert window['useful_FLOPs']==200 and window['intersecting_boundary_operations_excluded']==1
    assert m.credit(operations,rows,0,120)['useful_FLOPs']==300


def test_incomplete_duplicate_warm_unknown_and_nonfinite_evidence_is_rejected():
    a=(0,0,0,'forward',0,1024);b=(0,0,0,'backward',0,1024);operations={a:100,b:200}
    valid=[sample(a,1,0,1),sample(b,1,1,2)]
    cases=[valid[:1],valid+[valid[0]],[sample(a,0,0,1),valid[1]],
        [sample((0,0,0,'replay',0,1024),1,0,1),valid[1]],
        [sample(a,1,2,1),valid[1]],[sample(a,1,1,1),valid[1]],[sample(a,1,0,float('nan')),valid[1]]]
    for rows in cases:
        with pytest.raises(AssertionError):m.checked_bounds(operations,rows)


def test_twelve_completed_updates_cannot_be_smoothed_into_ten_passing_minutes():
    keys=[(rank,rank,0,'forward',0,1024) for rank in range(6)]
    operations={key:m.ledger.FLOPS//6 for key in keys};operations[keys[-1]]+=m.ledger.FLOPS-sum(operations.values())
    samples=[sample(key,repetition,50*(repetition-1),50*(repetition-1)+49) for repetition in range(1,13) for key in keys]
    coverage={rank:(0.,610.) for rank in range(6)}
    report=m.ten_minute_windows(operations,samples,coverage,0.)
    assert report['conservative_interval_above50'] and not report['all_ten_conservative_work_windows_above50']
    assert min(row['MFU_percent'] for row in report['windows'])==0
    assert report['work_crossing_internal_minute_boundaries_excluded']>0 and report['MFU_qualified'] is False
    with pytest.raises(AssertionError,match='same600seconds'):
        m.ten_minute_windows(operations,samples,{**coverage,3:(0.,599.9)},0.)
