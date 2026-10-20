"""CPU-only query attribution and conservative-bound sensitivity; no speed claim."""
import argparse,collections,hashlib,json,resource,time
from pathlib import Path
try:
    from . import large_sft_fresh_sustained_measurement as measurement
except ImportError:
    import large_sft_fresh_sustained_measurement as measurement
R=Path('/home/kd/Desktop/proj/gemma_swe');A=R/'benchmarks/results/training_perf/large_sft_mfu40_20261015'
def read(path):return json.loads(Path(path).read_text())
def ref(path):
    with Path(path).open('rb') as file:digest=hashlib.file_digest(file,'sha256').hexdigest()
    return dict(path=str(path),sha256=digest)


def run(output):
    began=time.monotonic();directory=A.parent/'gpu_queue/jobs/large-sft50-cache33-isolatedCPU-sustained-seed7-20261020-v4'
    proof_path=A/'cache33_sustained_seed7_readout_v4.json';proof=read(proof_path);assert proof['passed']
    job=read(directory/'job.json');path=job['command'][job['command'].index('--plan')+1];plan=read(path)
    results=[read(directory/f'worker/rank{rank}.result.json') for rank in range(6)]
    work=measurement.work;completion=measurement.completion;examples=read(plan['inputs'])['examples']
    spec=work.ledger.checkpoint_spec(plan['checkpoint_identity']['path']);assert spec['header_sha256']==plan['checkpoint_identity']['header_sha256']
    operations=work.native_operations(spec,examples,plan['token_stages']);samples=[];coverage={}
    for result in results:
        rows=result['rows'];coverage[result['rank']]=(rows[1]['start_monotonic_seconds'],rows[-1]['stop_monotonic_seconds'])
        samples.extend(completion.expand(result['packet_completion']['packet_samples'],plan['token_stages']))
    start=proof['measurement']['common600']['start_ns']/1e9;cases=[]
    for delay in (0.,.001,.005,.010,.020):
        delayed=[{**sample,'completion_observed_monotonic_seconds':sample['completion_observed_monotonic_seconds']+delay} for sample in samples]
        current=work.ten_minute_windows(operations,delayed,coverage,start)
        if delay==0:assert current==proof['measurement']['useful_work'],'Original useful-work accounting must reproduce exactly'
        assert current['interval']['useful_FLOPs']<=proof['measurement']['useful_work']['interval']['useful_FLOPs']
        assert all(row['useful_FLOPs']<=original['useful_FLOPs'] for row,original in zip(current['windows'],proof['measurement']['useful_work']['windows'],strict=True))
        if cases:
            assert current['interval']['MFU_percent']<=cases[-1]['common600_MFU_percent']
            assert all(row['MFU_percent']<=previous for row,previous in zip(current['windows'],cases[-1]['minute_MFU_percent'],strict=True))
        cases.append(dict(additional_observation_delay_seconds=delay,common600_MFU_percent=current['interval']['MFU_percent'],
            minute_MFU_percent=[row['MFU_percent'] for row in current['windows']],
            additional_boundary_operations_excluded=current['interval']['intersecting_boundary_operations_excluded']-proof['measurement']['useful_work']['interval']['intersecting_boundary_operations_excluded']))
    record=read(A/'GPU0_cache_traffic_readout_v1.json')['trace'];assert ref(record['path'])['sha256']==record['sha256']
    trace=read(record['path']);calls=collections.defaultdict(lambda:[0,0.]);query_threads=collections.defaultdict(lambda:[0,0.]);bounds=[]
    for row in trace['traceEvents']:
        if row.get('ph')!='X' or row.get('cat') not in ('cuda_runtime','cuda_driver'):continue
        calls[row['name']][0]+=1;calls[row['name']][1]+=row.get('dur',0);bounds.extend((row['ts'],row['ts']+row.get('dur',0)))
        if 'EventQuery' in row['name']:query_threads[str(row.get('tid'))][0]+=1;query_threads[str(row.get('tid'))][1]+=row.get('dur',0)
    report=dict(schema='large_sft_completion_poll_sensitivity_v1',complete=True,passed=True,source=ref(__file__),control=ref(proof_path),trace=record,
        original_interval_and_all10windows_reproduced_exactly=True,all_delayed_bounds_monotonically_reduce_or_preserve_credited_work=True,
        sensitivity=cases,trace_runtime_window_seconds=(max(bounds)-min(bounds))/1e6,
        runtime_API_counts_and_duration_us=dict(calls),EventQuery_threads_counts_and_duration_us=dict(query_threads),
        original_observer_sleep_seconds=.001,thread_identity_proven=False,
        scope='Retained short GPU0 profiler trace reports API activity including main/autograd/other threads; no query thread is definitively attributed to the completion observer. Positive artificial delays quantify conservative-bound resolution cost only, not real scheduling delay or attainable speedup. Inter-GPU progress polling, hardware PM20 sampling and100ms owner checks are not modified.',
        new_GPU_work=False,profile_overhead_causal_gain_proven=False,MFU_qualified=False,training_quality_qualified=False,
        seconds=time.monotonic()-began,CPU_seconds=time.process_time(),peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('x') as file:file.write(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args();run(args.output)
