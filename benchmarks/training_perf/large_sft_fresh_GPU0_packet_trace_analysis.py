"""Attribute the16 sampled GPU0 packets through real CUDA launch correlations.

Collection gaps are intentional and cannot be interpreted as idle GPU time.
Native VJP/decode annotation costs are samples, not end-to-end speed evidence.
"""
import argparse
from bisect import bisect_left,bisect_right
from collections import defaultdict
import json,re,resource,signal,time
from pathlib import Path
try:
    from .large_sft_fresh_GPU2_kernel_trace_analysis import grouped
    from .large_sft_transport_trace_analysis import bounds,sha
except ImportError:
    from large_sft_fresh_GPU2_kernel_trace_analysis import grouped
    from large_sft_transport_trace_analysis import bounds,sha

PACKET=re.compile(r'SFT_packet\[phase=(forward|backward),document=2,start=(\d+)\]')
VJP=re.compile(r'SFT_frozen_VJP\[L=(\d+),kind=([^,]+),M=(\d+),N=(\d+),K=(\d+)\]')
DECODE=re.compile(r'SFT_weight_decode\[L=(\d+),kind=([^\]]+)\]')


def analyze(trace):
    events=[row for row in trace['traceEvents'] if row.get('ph')=='X' and row.get('dur',0)>0]
    kernels=[row for row in events if row.get('cat')=='kernel']
    device=[row for row in events if row.get('cat') in ('kernel','gpu_memcpy','gpu_memset')]
    assert kernels and all(row['args']['device']==0 for row in device),'Missing kernels or foreign GPU activity'
    packets=sorted([row for row in events if row.get('cat')=='user_annotation' and PACKET.fullmatch(row['name'])],key=lambda row:row['ts'])
    assert len(packets)==16 and {(PACKET.fullmatch(row['name']).group(1),int(PACKET.fullmatch(row['name']).group(2))) for row in packets}=={
        (phase,start) for phase in ('forward','backward') for start in range(24*1024,32*1024,1024)}
    assert len({(row['pid'],row['tid']) for row in packets})==1
    assert all(bounds(a)[1]<=bounds(b)[0] for a,b in zip(packets,packets[1:]))
    process=packets[0]['pid'];runtime=[row for row in events if row.get('cat') in ('cuda_runtime','cuda_driver') and row['pid']==process]
    by_thread=defaultdict(list)
    for row in runtime:by_thread[row['tid']].append(row)
    for rows in by_thread.values():rows.sort(key=lambda row:row['ts'])
    starts={tid:[row['ts'] for row in rows] for tid,rows in by_thread.items()}
    kernel_by_id=defaultdict(list)
    for index,row in enumerate(kernels):kernel_by_id[row['args'].get('correlation')].append(index)
    def submitted(window,*,thread=None):
        first,last=bounds(window);rows=[]
        for tid,values in by_thread.items():
            if thread is not None and tid!=thread:continue
            lo=bisect_left(starts[tid],first);hi=bisect_right(starts[tid],last)
            rows.extend(row for row in values[lo:hi] if bounds(row)[1]<=last+1e-6)
        correlations={row.get('args',{}).get('correlation') for row in rows};correlations.discard(None)
        indices={index for value in correlations for index in kernel_by_id[value]}
        return rows,[kernels[index] for index in sorted(indices)]
    packet_rows=[];phase_kernels=defaultdict(list)
    for packet in packets:
        match=PACKET.fullmatch(packet['name']);phase=match.group(1);calls,submitted_kernels=submitted(packet)
        assert submitted_kernels,'A selected packet has no launch-correlated CUDA kernels'
        phase_kernels[phase].extend(submitted_kernels)
        packet_rows.append(dict(phase=phase,start=int(match.group(2)),CPU_annotation_us=packet['dur'],
            runtime_threads=sorted({row['tid'] for row in calls}),runtime_calls=len(calls),correlated_kernel_records=len(submitted_kernels),
            correlated_kernel_seconds=sum(row['dur'] for row in submitted_kernels)/1e6))
    summaries=defaultdict(list)
    for row in events:
        if row.get('cat')!='user_annotation' or row['pid']!=process:continue
        match=VJP.fullmatch(row['name']);decode=DECODE.fullmatch(row['name'])
        if not match and not decode:continue
        _,submitted_kernels=submitted(row,thread=row['tid']);assert submitted_kernels,'Owner annotation has no correlated kernel'
        if match:
            layer,kind,m,n,k=match.groups();key=('VJP',int(layer),kind,int(m),int(n),int(k))
        else:
            layer,kind=decode.groups();key=('decode',int(layer),kind,None,None,None)
        summaries[key].append(dict(CPU_us=row['dur'],kernel_us=sum(kernel['dur'] for kernel in submitted_kernels),
            kernel_names=sorted({kernel['name'] for kernel in submitted_kernels})))
    records=[]
    for key,values in summaries.items():
        operation,layer,kind,m,n,k=key;seconds=sum(value['kernel_us'] for value in values)/1e6
        item=dict(operation=operation,layer=layer,projection=kind,rows=m,N=n,K=k,calls=len(values),
            CPU_annotation_seconds=sum(value['CPU_us'] for value in values)/1e6,correlated_kernel_seconds=seconds,
            kernel_names=sorted({name for value in values for name in value['kernel_names']}))
        if operation=='VJP':item['sampled_effective_GEMM_TFLOPs_per_second']=2*m*n*k*len(values)/seconds/1e12
        records.append(item)
    assert any(row['operation']=='VJP' for row in records) and any(row['operation']=='decode' for row in records)
    return dict(schema='large_sft_GPU0_packet_trace_analysis_v1',physical_gpu=0,
        all16_packet_annotations_and_correlated_CUDA_kernels_verified=True,packet_samples=packet_rows,
        phase_kernel_sums={phase:grouped(rows) for phase,rows in phase_kernels.items()},
        owner_records=sorted(records,key=lambda row:row['correlated_kernel_seconds'],reverse=True),
        trace_kernel_records=len(kernels),whole_update_activity_budget_claimed=False,causal_bottleneck_proven=False,
        hardware_bound_claimed=False,MFU_qualified=False,speed_promoted=False,
        scope='Sixteen instrumented joined packet samples. CPU launch correlations include autograd worker threads. Owner correlations use their own CPU thread; GPU execution can follow the annotation end. CPU/kernel sums overlap; effective native GEMM rates are samples and not model MFU. Disabled-collection gaps are not GPU idle time.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--readout',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    resource.setrlimit(resource.RLIMIT_AS,(12*2**30,12*2**30));resource.setrlimit(resource.RLIMIT_CPU,(120,125))
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('Bounded CPU packet analysis')));signal.alarm(170)
    began=time.monotonic();proof=json.loads(args.readout.read_text())
    assert proof['passed'] and proof['instrumented_kernel_trace_closed'] and proof['profile_excluded_from_performance_promotion']
    assert proof['all18_owned_gradient_words_exact'] and proof['all880_endpoint_words_exact']
    record=proof['GPU0_packet_kernel_profile']['trace'];path=Path(record['path'])
    assert 0<path.stat().st_size<=512*2**20 and sha(path)==record['sha256']
    with path.open() as file:report=analyze(json.load(file))
    report.update(model_readout=dict(path=str(args.readout),sha256=sha(args.readout)),trace=record,
        source=dict(path=str(Path(__file__).absolute()),sha256=sha(__file__)),analysis_seconds=time.monotonic()-began,
        peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        CPU_seconds=resource.getrusage(resource.RUSAGE_SELF).ru_utime+resource.getrusage(resource.RUSAGE_SELF).ru_stime)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x') as file:file.write(json.dumps(report,indent=2,allow_nan=False)+'\n')
