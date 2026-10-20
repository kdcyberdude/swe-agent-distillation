"""Describe GPU2 activity unions and CPU calls without treating busy time as MFU."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import resource
import time
try:
    from .large_sft_transport_trace_analysis import Intervals,bounds,sha,activity_budget
except ImportError:
    from large_sft_transport_trace_analysis import Intervals,bounds,sha,activity_budget

PACKET=re.compile(r'SFT_packet\[phase=backward,document=2,start=(\d+)\]')


def grouped(rows):
    groups=defaultdict(list)
    for row in rows:groups[row['name']].append(row['dur'])
    return sorted([dict(name=name,calls=len(values),summed_seconds=sum(values)/1e6,
        maximum_call_us=max(values)) for name,values in groups.items()],key=lambda row:row['summed_seconds'],reverse=True)


def analyze(trace):
    events=[row for row in trace['traceEvents'] if row.get('ph')=='X' and row.get('dur',0)>0]
    kernels=[row for row in events if row.get('cat')=='kernel'];copies=[row for row in events if row.get('cat')=='gpu_memcpy']
    sets=[row for row in events if row.get('cat')=='gpu_memset']
    assert kernels and all(row['args']['device']==2 for row in kernels+copies+sets),'Foreign GPU activity'
    all_device=kernels+copies+sets;coverage=Intervals(bounds(row) for row in all_device)
    first,last=coverage.rows[0][0],coverage.rows[-1][1];occupied=coverage.fraction(first,last)*(last-first)
    gaps=[dict(start_trace_us=a[1],end_trace_us=b[0],seconds=(b[0]-a[1])/1e6) for a,b in zip(coverage.rows,coverage.rows[1:])]
    windows=[row for row in events if row.get('cat')=='user_annotation' and PACKET.fullmatch(row['name'])]
    assert len(windows)==8 and {int(PACKET.fullmatch(row['name']).group(1)) for row in windows}==set(range(24*1024,32*1024,1024))
    assert len({(row['pid'],row['tid']) for row in windows})==1
    window_union=Intervals(bounds(row) for row in windows);assert len(window_union.rows)==8,'Nested/overlapping CPU packet windows'
    process=windows[0]['pid']
    def inside(row):
        # CUDA autograd executes on an engine thread while the packet caller
        # waits. Include that thread, retaining temporal rather than causal scope.
        return row['pid']==process and window_union.fraction(*bounds(row))>=1-1e-6
    runtime=[row for row in events if row.get('cat')=='cuda_runtime'];selected_runtime=[row for row in runtime if inside(row)]
    labels=[row for row in events if row.get('cat')=='user_annotation' and row['name'].startswith('SFT_') and inside(row)]
    correlations={row.get('args',{}).get('correlation') for row in selected_runtime};correlations.discard(None)
    submitted=[row for row in kernels if row['args'].get('correlation') in correlations]
    return dict(schema='large_sft_fresh_GPU2_kernel_trace_analysis_v1',physical_gpu=2,
        activity_budget=activity_budget(kernels,copies),kernel_records=len(kernels),copy_records=len(copies),memset_records=len(sets),
        all_device_activity_union_seconds=occupied/1e6,observed_device_activity_envelope_seconds=(last-first)/1e6,
        no_traced_device_activity_within_envelope_seconds=(last-first-occupied)/1e6,
        longest_gaps_between_traced_device_activities=sorted(gaps,key=lambda row:row['seconds'],reverse=True)[:20],
        CUDA_runtime_calls_entire_trace=grouped(runtime),eight_packet_CPU_runtime_calls=grouped(selected_runtime),
        eight_packet_nested_annotations=grouped(labels),CPU_packet_windows=windows,
        CPU_runtime_threads_in_packet_windows=sorted({row['tid'] for row in selected_runtime}),
        eight_packet_correlated_kernel_records=len(submitted),eight_packet_correlated_kernel_sums=grouped(submitted),
        causal_slowdown_proven=False,hardware_bound_claimed=False,MFU_qualified=False,speed_promoted=False,
        scope='OneinstrumentedupdateonGPU2. Intervalunionsdeduplicateoverlap;kernel/runtime/annotationtimesumsarenotadditive. CPUwindowsselect8doc2backwardpacketsandtemporallycontainedcallsonallthreadsofthisprocess,includingCUDAautogradengine;timingcontainmentdoesnotproveoperationownership. CorrelatedGPUkernelssubmittedtherecanexecuteoutsideCPUwindows. Tracegapsdonotidentifyrecoverabletime;pollingkernelsarenotusefulwork. NoCUPTIdatatrafficcounterorsustainedtrainingclaim.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--readout',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    began=time.monotonic();proof=json.loads(args.readout.read_text());assert proof['passed'] and proof['instrumented_kernel_trace_closed'] and proof['profile_excluded_from_performance_promotion']
    record=proof['GPU2_kernel_profile']['trace'];path=Path(record['path']);assert sha(path)==record['sha256'] and path.stat().st_size==proof['GPU2_kernel_profile']['bytes']
    with path.open() as file:report=analyze(json.load(file))
    report.update(model_readout=dict(path=str(args.readout),sha256=sha(args.readout)),trace=record,
        source=dict(path=str(Path(__file__).absolute()),sha256=sha(__file__)),analysis_seconds=time.monotonic()-began,
        peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        CPU_seconds=resource.getrusage(resource.RUSAGE_SELF).ru_utime+resource.getrusage(resource.RUSAGE_SELF).ru_stime,
        address_space_bound_bytes=resource.getrlimit(resource.RLIMIT_AS)[0],CPU_time_bound_seconds=resource.getrlimit(resource.RLIMIT_CPU)[0])
    with args.output.open('x') as file:file.write(json.dumps(report,indent=2,allow_nan=False)+'\n')
