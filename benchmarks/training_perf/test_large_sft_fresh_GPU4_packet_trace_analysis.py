import pytest
from benchmarks.training_perf import large_sft_fresh_GPU4_packet_trace_analysis as model
from benchmarks.training_perf.test_large_sft_fresh_GPU0_packet_trace_analysis import fixture as original_fixture


def fixture():
    trace=original_fixture()
    for row in trace['traceEvents']:
        if row['cat']=='kernel':row['args']['device']=4
    return trace


def test_original_correlation_analysis_keeps_delayed_engine_thread_work_and_natural_tail():
    result=model.analyze(fixture())
    assert result['physical_gpu']==4 and len(result['packet_samples'])==16
    assert {(row['rows'],row['calls']) for row in result['owner_records'] if row['operation']=='VJP'}=={(1024,7),(468,1)}
    source=model.source()
    for before,after in reversed(model.SEAMS):source=source.replace(after,before,1)
    assert source==model.inspect.getsource(model.parent.analyze)


def test_foreign_GPU_and_missing_real_launch_correlations_reject():
    trace=fixture();next(row for row in trace['traceEvents'] if row['cat']=='kernel')['args']['device']=0
    with pytest.raises(AssertionError,match='foreign GPU'):model.analyze(trace)
    trace=fixture();next(row for row in trace['traceEvents'] if row['cat']=='kernel')['args']['correlation']=-1
    with pytest.raises(AssertionError,match='no launch-correlated'):model.analyze(trace)
