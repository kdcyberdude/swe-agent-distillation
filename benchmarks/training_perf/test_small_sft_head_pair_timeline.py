"""Exercise overlapping GPU spans, delayed launches, GC and correlation joins."""
from benchmarks.training_perf.small_sft_head_pair_timeline import analyze


def test_correlates_delayed_activity_without_adding_overlapping_spans():
    def event(name, category, start, duration, **args):
        return dict(name=name, cat=category, ph='X', pid=1, tid=1,
                    ts=start, dur=duration, args=args)
    events = [event('diagnostic.host_clock_anchor', 'user_annotation', 90, 1)]
    for case in ('control_before', 'head_pair', 'control_after'):
        for sample in range(7):
            index = len(events)
            start = index*100
            events += [
                event(f'{case}/sample_{sample}', 'user_annotation', start, 20),
                event('own8.forward', 'user_annotation', start+1, 10),
                event('aten::mm', 'cpu_op', start+2, 2, **{'External id': index}),
                event('cudaLaunchKernel', 'cuda_runtime', start+2, 1, correlation=index+1),
                event('matmul', 'kernel', start+30, 10, **{'External id': index}),
                event('ncclRecv', 'kernel', start+35, 15, correlation=index+1),
                event('unmapped', 'kernel', start+45, 1),
            ]
    report = dict(rank=0, clock_anchor=dict(before_ns=89_000, after_ns=92_000),
                  gc_events=[dict(phase='start', generation=0, monotonic_ns=101_000),
                             dict(phase='stop', generation=0, monotonic_ns=105_000)])
    result = analyze(dict(traceEvents=events), report)
    assert result['CPU_trace_minus_monotonic_us'] == [-1., 1.]
    row = result['rows'][0]
    assert row['gpu_span_us'] == [130, 150]
    assert row['gpu_active_us'] == 20
    assert row['NCCL_union_us'] == 15 and row['non_NCCL_union_us'] == 10
    assert row['overlap_us'] == 5 and row['gpu_gaps_us'] == 0
    assert row['provider_union_us'] == {'own8.forward': 20}
    assert len(row['unmapped_GPU_in_span']) == 1
    assert row['gc_overlap_us'] == 4
    assert result['rows'][1]['gc_overlap_us'] == 0
