from benchmarks.training_perf import large_sft_host_transfer_probe as candidate


def test_global_interval_uses_first_start_last_stop_and_bidirectional_bytes():
    rows=[dict(rank=r,start_monotonic=10+r*.1,stop_monotonic=12+r*.1) for r in range(6)]
    one=candidate.summarize(rows,10**9,8,'D2H')
    both=candidate.summarize(rows,10**9,8,'duplex')
    assert one['seconds']==2.5 and one['aggregate_GBps']==19.2
    assert both['total_bytes']==2*one['total_bytes']
    assert both['directional_GBps_per_GPU']==one['effective_GBps_per_GPU']
