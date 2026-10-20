"""Separate persistent Marlin shapes by exact executed order and CPU witnesses."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import re,resource,statistics,time
try:
    from .large_sft_transport_trace_analysis import sha,bounds,Intervals
except ImportError:
    from large_sft_transport_trace_analysis import sha,bounds,Intervals

PACKET=re.compile(r'SFT_packet\[phase=backward,document=(\d+),start=(\d+)\]')


def native_calls(phase,document,chunk,indices,lengths):
    last=(lengths[document]-1)//1024
    for layer in (indices if phase=='F' else reversed(indices)):
        if phase=='F':calls=[(projection,chunk) for projection in ('QKV','O','gate_up','down')]
        elif layer%6==5:calls=[('QKV_current',chunk)]
        else:
            # LocalLayer.backward prepares previous K/V before replaying the
            # current block; only the first (tail) replay lacks a cached base.
            calls=([('QKV_lookahead',chunk-1)] if chunk else [])+[('QKV_current',chunk)]*(chunk==last)
        for projection,source_chunk in calls:
            rows=min(1024,lengths[document]-source_chunk*1024);assert rows>0
            yield dict(phase=phase,document=document,chunk=chunk,source_chunk=source_chunk,layer=layer,projection=projection,rows=rows)


def assign(kernels,program,indices,windows,runtime,lengths):
    expected=[];operation=0
    for row in program:
        if row['kind']!='compute':continue
        phase,document,stage,chunk=row['task'];assert phase in ('F','B') and stage==0
        for identity in native_calls(phase,document,chunk,indices,lengths):
            for part in range(1+bool(identity['rows']%64)):expected.append(dict(**identity,operation=operation,part=part))
            operation+=1
    kernels=sorted(kernels,key=lambda row:row['ts']);assert len(kernels)==len(expected) and kernels
    assert len({row['args']['stream'] for row in kernels})==1,'Order attribution requires one compute stream'
    for kernel,identity in zip(kernels,expected,strict=True):
        m_blocks=int(kernel['name'].split('marlin::Marlin<',1)[1].split('>',1)[0].split(',')[5])
        assert m_blocks==(4 if identity['part']==0 else (identity['rows']%64+15)//16),'Marlin bulk/tail variant disagrees with natural rows'
    dispatches=defaultdict(list)
    for row in runtime:
        correlation=row.get('args',{}).get('correlation')
        if correlation is not None:dispatches[correlation].append(row)
    matched=[]
    for window in windows:
        document,start=map(int,PACKET.fullmatch(window['name']).groups());first,last=bounds(window)
        observed=[]
        for kernel,identity in zip(kernels,expected,strict=True):
            calls=dispatches[kernel['args'].get('correlation')]
            if any(call['pid']==window['pid'] and first<=call['ts'] and bounds(call)[1]<=last for call in calls):
                observed.append({key:identity[key] for key in ('phase','document','chunk','source_chunk','layer','projection','rows','part')})
        calls=list(native_calls('B',document,start//1024,indices,lengths))
        wanted=[dict(**identity,part=part) for identity in calls for part in range(1+bool(identity['rows']%64))]
        assert observed==wanted,'CPU dispatch witnesses disagree with static Marlin order'
        matched.append(dict(document=document,start=start,all_backward_layer_QKV_logical_calls_matched=len(calls),all_bulk_and_tail_kernels_matched=len(observed)))
    assert matched,'Independent CPU dispatch witnesses are required'
    return list(zip(kernels,expected,strict=True)),matched


def analyze(trace,compiled):
    assert compiled['gpus'][0]==2 and compiled['lengths']==[32140,32101,32212,32142,32078,32157]
    events=[row for row in trace['traceEvents'] if row.get('ph')=='X' and row.get('dur',0)>0]
    kernels=[row for row in events if row.get('cat')=='kernel'];assert kernels and all(row['args']['device']==2 for row in kernels)
    marlin=[row for row in kernels if 'marlin::Marlin' in row['name']]
    runtime=[row for row in events if row.get('cat')=='cuda_runtime']
    windows=[row for row in events if row.get('cat')=='user_annotation' and PACKET.fullmatch(row['name'])]
    assert len(windows)==8 and {(int(PACKET.fullmatch(row['name']).group(1)),int(PACKET.fullmatch(row['name']).group(2))) for row in windows}=={(2,start) for start in range(24*1024,32*1024,1024)}
    assigned,witnesses=assign(marlin,compiled['programs'][0],list(range(9)),windows,runtime,compiled['lengths']);groups=defaultdict(list);operations=defaultdict(list)
    for kernel,identity in assigned:
        operations[identity['operation']].append((kernel,identity))
    for items in operations.values():
        identity=items[0][1]
        groups[identity['phase'],identity['layer'],identity['projection'],identity['rows']].append(sum(kernel['dur'] for kernel,_ in items))
    records=[dict(phase=key[0],layer=key[1],projection=key[2],rows=key[3],calls=len(values),median_us=statistics.median(values),
        summed_seconds=sum(values)/1e6) for key,values in sorted(groups.items())]
    assert len(assigned)==8910 and len(operations)==8640 and all(row['calls']==186 for row in records if row['rows']==1024)
    devices=[row for row in events if row.get('cat') in ('kernel','gpu_memcpy','gpu_memset')];coverage=Intervals(bounds(row) for row in devices)
    first,last=coverage.rows[0][0],coverage.rows[-1][1]
    gemms=[row for row in kernels if 'marlin::Marlin' in row['name'] or row['name']=='_matmul' or ('cutlass' in row['name'] and 'gemm' in row['name'])]
    last_gemm=max(bounds(row)[1] for row in gemms)
    gaps=sorted([(b[0]-a[1],a[1],b[0]) for a,b in zip(coverage.rows,coverage.rows[1:])],reverse=True)[:20];contexts=[]
    for duration,start,stop in gaps:
        overlap=defaultdict(float)
        for row in runtime:
            amount=max(0.,min(stop,bounds(row)[1])-max(start,row['ts']))
            if amount:overlap[row['name']]+=amount/1e6
        contexts.append(dict(seconds=duration/1e6,start_trace_us=start,end_trace_us=stop,
            after_last_GEMM=start>=last_gemm,CPU_runtime_overlap_sums=sorted([dict(name=name,seconds=value) for name,value in overlap.items()],key=lambda row:row['seconds'],reverse=True)[:5]))
    return dict(schema='large_sft_GPU2_ordered_Marlin_trace_v3',Marlin_logical_calls=len(operations),Marlin_bulk_and_tail_kernels=len(assigned),independent_CPU_dispatch_witnesses=witnesses,records=records,
        all_post_last_GEMM_envelope_seconds=(last-last_gemm)/1e6,all_post_last_GEMM_activity_union_seconds=coverage.fraction(last_gemm,last)*(last-last_gemm)/1e6,
        longest_gap_runtime_context=contexts,causal_gain_proven=False,hardware_bound_claimed=False,MFU_qualified=False,
        scope='SingleinstrumentedGPU2update. ExecutedF/Borderassigns4nativeforwardprojectionsperlayer. Localbackwardfirstpreparesprevious-blockQKV,thenreplaysthecurrentblockusingcachedbaseexceptforfreshcurrenttail;globalbackwardalwayscomputescurrentQKV. All8910bulk/tailvariantsmustmatchtheirrepresentedrows,andall8independentCPUdispatchwindowsmustmatchlookahead/currentidentities(including17logicalcalls/26kernelsforthefirsttail). CostsSUMbothkernelsperlogicalcallbutexcludeinter-launchgaps. Coarsenativekernelgridalonecannotidentifymatrixshape. CPUruntimeoverlapwithidleintervalsisdescriptiveandcanincludeprofileroverhead;notadditiveorcausal. Post-last-GEMMenvelopeincludesallreduction/Adam/diagnosticworkandwaits;notafinite-checksavingclaim.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--readout',type=Path,required=True);parser.add_argument('--compiled',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    began=time.monotonic();proof=json.loads(args.readout.read_text());assert proof['passed'] and proof['instrumented_kernel_trace_closed']
    record=proof['GPU2_kernel_profile']['trace'];assert sha(record['path'])==record['sha256']
    with Path(record['path']).open() as file:report=analyze(json.load(file),json.loads(args.compiled.read_text())['records'][1]['compiled'])
    report.update(source=dict(path=str(Path(__file__).absolute()),sha256=sha(__file__)),model_readout=dict(path=str(args.readout),sha256=sha(args.readout)),
        compiled=dict(path=str(args.compiled),sha256=sha(args.compiled)),trace=record,seconds=time.monotonic()-began,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
    with args.output.open('x') as file:file.write(json.dumps(report,indent=2,allow_nan=False)+'\n')
