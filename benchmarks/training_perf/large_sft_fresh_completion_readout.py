"""Close the fresh six-device event/host-copy witness, without SFT credit."""
import argparse
import json
import math
from pathlib import Path
import statistics

try:
    from . import large_sft_completion_bounds_probe as probe
except ImportError:
    import large_sft_completion_bounds_probe as probe

base=probe.base


def validate_rank(result,plan,rank,uuid):
    assert result['schema']=='large_sft_completion_bounds_GPU_rank_v1' and result['rank']==rank and result['passed']
    assert result['source_sha256']==plan['source_sha256']
    assert result['runtime_uuid'].lower().removeprefix('gpu-')==uuid.lower().removeprefix('gpu-')
    assert result['all_actual_completion_witnesses_passed'] and result['all_observer_threads_closed']
    assert not result['native_SFT_work_executed'] and not result['MFU_qualified'] and not result['model_overhead_qualified']
    assert 0<result['peak_host_RSS_bytes']<=plan['rank_host_cap_bytes']
    assert 0<result['peak_GPU_reserved_bytes']<=plan['GPU_cap_bytes'] and 0<result['wall_seconds']<=plan['worker_seconds']
    functional=result['functional_proof'];observer=functional['observer']
    assert functional['pinned_host_copy_values_exact'] and functional['all_queries_on_owning_device_and_background_thread']
    assert functional['all_upper_bounds_after_successful_query_and_host_read']
    assert observer['rank']==rank and observer['all_events_observed_and_observer_thread_closed']
    assert observer['CPU_lower_before_enqueue_and_upper_after_CUDA_query'] and not observer['actual_GPU_execution_verified']
    count=plan['functional_events'];assert count==128 and observer['observed_operations']==len(observer['samples'])==len(functional['witnesses'])==count
    first,last=observer['coverage_monotonic_seconds'];assert math.isfinite(first) and math.isfinite(last) and 0<=first<last
    for index,(row,witness) in enumerate(zip(observer['samples'],functional['witnesses'],strict=True)):
        expected=probe.sample(rank,index)
        assert all(row[key]==value for key,value in expected.items()) and witness['index']==index
        assert first<=row['enqueue_before_monotonic_seconds']<witness['after_query_and_host_read']<=row['completion_observed_monotonic_seconds']<=last
    timings=result['timings'];assert len(timings)==6
    assert [row['arm'] for row in timings]==(['control','observed','observed','control','control','observed'] if rank%2==0 else ['observed','control','control','observed','observed','control'])
    for row in timings:
        assert row['operations']==plan['timing_events']==4620 and row['includes_final_CUDA_wait'] and row['observer_finish_outside_first_clock']
        assert row['actual_original_operation_bytes_exact'] and math.isfinite(row['seconds']) and 0<row['seconds']<=row['seconds_including_observer_retirement']<=result['wall_seconds']
    medians={arm:statistics.median(row['seconds'] for row in timings if row['arm']==arm) for arm in ('control','observed')}
    return dict(rank=rank,**medians,synthetic_median_delta_seconds=medians['observed']-medians['control'],functional_events=count)


def validate_command(command):
    assert Path(command[0]).resolve()==(Path(__file__).parents[1]/'.venv/bin/torchrun').resolve()
    assert '--standalone' in command and '--nproc-per-node=6' in command
    assert not any(value in command for value in ('-m','--module','--no-python'))
    assert str(Path(probe.__file__).absolute()) in command


def closed(directory):
    directory=Path(directory);evidence={}
    def read(path):
        path=Path(path);assert path.is_file() and path.stat().st_size<=16*2**20
        evidence[str(path)]=base.sha(path);return json.loads(path.read_text())
    job,launch,receipt=[read(directory/name) for name in ('job.json','launch.json','receipt.json')]
    assert receipt['exit_code']==0 and receipt['reason']=='completed' and not receipt['timed_out']
    assert job['gpus']==launch['gpus']==receipt['gpus']==list(range(6))
    pins=job['source_sha256'];assert launch['job_sha256']==base.sha(directory/'job.json') and launch['source_sha256']==pins
    for name,digest in pins.items():assert base.sha(directory/'sources'/digest)==digest,name
    command=job['command'];validate_command(command)
    path=command[command.index('--plan')+1];plan=read(directory/'sources'/pins[path])
    assert all(pins.get(name)==digest for name,digest in plan['source_sha256'].items())
    assert plan['mode']=='CUDA_completion_bounds' and plan['updates']==0 and plan['worker_seconds']==60
    assert plan['functional_events']==128 and plan['timing_events']==4620 and plan['measured_passes_per_arm']==3
    assert plan['functional_sleep_cycles']==20000000 and plan['timing_sleep_cycles']==1000000
    assert plan['GPU_cap_bytes']==2**30 and plan['rank_host_cap_bytes']==2*2**30
    for module in (probe,probe.completion):assert pins[str(Path(module.__file__).absolute())]==base.sha(module.__file__)
    results=[read(directory/'worker'/f'rank{rank}/result.json') for rank in range(6)]
    records=[validate_rank(result,plan,rank,launch['uuids'][rank]) for rank,result in enumerate(results)]
    return dict(schema='large_sft_fresh_completion_GPU_admission_v1',admitted=True,passed=True,
        all768_real_end_event_DtoH_CPU_bounds_and_owning_devices_passed=True,all_observer_threads_closed=True,
        records=records,whole_queue_job_seconds=receipt['wall_seconds'],source_sha256=plan['source_sha256'],evidence_sha256=evidence,
        native_SFT_work_executed=False,model_overhead_qualified=False,MFU_qualified=False,scope=__doc__)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--closed',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    with args.output.open('x') as file:file.write(json.dumps(closed(args.closed),indent=2,allow_nan=False)+'\n')
