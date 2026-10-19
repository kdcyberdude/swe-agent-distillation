from copy import deepcopy
from pathlib import Path
import pytest
from benchmarks.training_perf import large_sft_fresh_completion_readout as reader


def proof(rank):
    plan=dict(source_sha256={'observer':'hash'},rank_host_cap_bytes=2*2**30,GPU_cap_bytes=2**30,worker_seconds=60,functional_events=128,timing_events=4620)
    observer=dict(rank=rank,all_events_observed_and_observer_thread_closed=True,CPU_lower_before_enqueue_and_upper_after_CUDA_query=True,
        actual_GPU_execution_verified=False,observed_operations=128,coverage_monotonic_seconds=[1.,4.],
        samples=[dict(**reader.probe.sample(rank,i),enqueue_before_monotonic_seconds=2.,completion_observed_monotonic_seconds=3.) for i in range(128)])
    order=['control','observed','observed','control','control','observed']
    if rank%2:order=order[::-1]
    result=dict(schema='large_sft_completion_bounds_GPU_rank_v1',rank=rank,passed=True,source_sha256=plan['source_sha256'],runtime_uuid='GPU-abc',
        all_actual_completion_witnesses_passed=True,all_observer_threads_closed=True,native_SFT_work_executed=False,MFU_qualified=False,model_overhead_qualified=False,
        peak_host_RSS_bytes=2**29,peak_GPU_reserved_bytes=2**20,wall_seconds=10.,functional_proof=dict(observer=observer,
            witnesses=[dict(index=i,after_query_and_host_read=2.5) for i in range(128)],pinned_host_copy_values_exact=True,
            all_queries_on_owning_device_and_background_thread=True,all_upper_bounds_after_successful_query_and_host_read=True),
        timings=[dict(arm=arm,operations=4620,includes_final_CUDA_wait=True,observer_finish_outside_first_clock=True,
            actual_original_operation_bytes_exact=True,seconds=1.,seconds_including_observer_retirement=1.1) for arm in order])
    return result,plan


def test_all_six_rank_identities_alternating_orders_and_768_bounds_are_required():
    for rank in range(6):
        result,plan=proof(rank);actual=reader.validate_rank(result,plan,rank,'GPU-abc')
        assert actual['functional_events']==128 and actual['synthetic_median_delta_seconds']==0


@pytest.mark.parametrize('bad',('UUID','host_value','thread','timestamp','missing','identity','cap','timing'))
def test_stale_or_incomplete_completion_witness_cannot_admit_observer(bad):
    result,plan=proof(2);result=deepcopy(result)
    if bad=='UUID':result['runtime_uuid']='GPU-wrong'
    if bad=='host_value':result['functional_proof']['pinned_host_copy_values_exact']=False
    if bad=='thread':result['all_observer_threads_closed']=False
    if bad=='timestamp':result['functional_proof']['witnesses'][0]['after_query_and_host_read']=3.1
    if bad=='missing':result['functional_proof']['observer']['samples'].pop()
    if bad=='identity':result['functional_proof']['observer']['samples'][0]['rank']=1
    if bad=='cap':result['peak_GPU_reserved_bytes']=2**30+1
    if bad=='timing':result['timings'][0]['actual_original_operation_bytes_exact']=False
    with pytest.raises(AssertionError):reader.validate_rank(result,plan,2,'GPU-abc')


def test_only_direct_torchrun_entrypoint_matches_queue_launch_policy():
    command=[str(Path(reader.__file__).parents[1]/'.venv/bin/torchrun'),'--standalone','--nproc-per-node=6',str(Path(reader.probe.__file__).absolute())]
    reader.validate_command(command)
    for value in ('-m','--module','--no-python'):
        with pytest.raises(AssertionError):reader.validate_command(command+[value])
    with pytest.raises(AssertionError):reader.validate_command(['/usr/bin/python3']+command[1:])
