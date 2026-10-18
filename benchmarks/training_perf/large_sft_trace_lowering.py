"""Qualify native CUDA launch coverage and separate lowered kernel positions.

An apply annotation describes the whole operator problem, which can lower to
multiple CUDA launches. These positions are separate timing strata. Resource
exclusion and overlap describe geometry, not a causal performance result.
"""
from collections import defaultdict
import inspect
import statistics

try:
    from . import large_sft_transport_trace_analysis as parent
    from . import large_sft_trace_stream as stream
except ImportError:
    import large_sft_transport_trace_analysis as parent
    import large_sft_trace_stream as stream


def read(path):
    trace,stats=stream.read(path)
    native={row['args']['External id'] for row in trace['traceEvents'] if row.get('cat')=='cpu_op' and row.get('name')=='_C::marlin_gemm'}
    launches=[]
    with parent.Path(path).open() as file:
        for kind,row in stream.events(file):
            if kind!='event':continue
            if row.get('cat') in ('cuda_runtime','cuda_driver') and row.get('args',{}).get('External id') in native and 'launch' in row.get('name','').lower() and 'kernel' in row['name'].lower():
                launches.append(row)
    trace['traceEvents'].extend(launches)
    return trace,{**stats,'retained_native_CUDA_kernel_launch_APIs':len(launches),'raw_trace_passes':2}


def source():
    original=inspect.getsource(parent.analyze);before='    return dict(rank=rank,'
    after='    _capture_locals(locals())\n'+before
    assert original.count(before)==1
    changed=original.replace(before,after,1);assert changed.replace(after,before,1)==original
    return changed


def analyze(trace,rank,layers,expected_annotations=None):
    state={};scope={**vars(parent),'_capture_locals':state.update}
    exec(compile(source(),__file__+':original_parser_readonly_locals','exec'),scope)
    result=scope['analyze'](trace,rank,layers,expected_annotations)
    dispatches=state['dispatches'];apis={};native_kernels={};annotation_rows=defaultdict(list)
    for row in state['events']:
        args=row.get('args',{});external=args.get('External id')
        if row.get('cat') not in ('cuda_runtime','cuda_driver') or external not in dispatches:continue
        if 'launch' not in row.get('name','').lower() or 'kernel' not in row['name'].lower():continue
        cpu,tag=dispatches[external];assert tag is not None
        assert (row['pid'],row['tid'])==(cpu['pid'],cpu['tid'])
        assert cpu['ts']-1e-3<=row['ts'] and row['ts']+row['dur']<=cpu['ts']+cpu['dur']+1e-3
        key=external,args['correlation'];assert key not in apis;apis[key]=row
    for row in state['kernels']:
        args=row['args'];external=args.get('External id')
        if external not in dispatches:continue
        key=external,args['correlation'];assert key not in native_kernels;native_kernels[key]=row
    assert apis and set(apis)==set(native_kernels),'Native CUDA launch API/GPU coverage differs'
    for key,row in native_kernels.items():
        annotation_rows[id(dispatches[key[0]][1])].append((apis[key],row))
    order={};histogram=defaultdict(int)
    for rows in annotation_rows.values():
        rows.sort(key=lambda pair:(pair[0]['ts'],pair[0]['args']['correlation']));histogram[len(rows)]+=1
        for ordinal,(api,kernel) in enumerate(rows):order[id(kernel)]=(ordinal,len(rows),api)
    kernel_rows={(row['args']['External id'],row['ts'],row['dur'],row['args']['stream']):row for row in state['marlin'] if row['args'].get('External id') in dispatches}
    assert len(kernel_rows)==sum(row['args'].get('External id') in dispatches for row in state['marlin'])
    shared=state['device']['sharedMemPerMultiprocessor'];shared_intervals={};groups={};samples=[]
    for sample in result['samples']:
        kernel=kernel_rows[sample['external_id'],sample['ts'],sample['duration_us'],sample['stream']]
        ordinal,count,api=order[id(kernel)];old=sample['group'];key=old,ordinal,count
        if key not in groups:groups[key]=len(groups)
        threshold=shared-kernel['args']['shared memory'];resource_key=sample['stream'],threshold
        if resource_key not in shared_intervals:
            shared_intervals[resource_key]=parent.Intervals(parent.bounds(row) for row in state['network']
                if row['args']['stream']!=sample['stream'] and row['args']['shared memory']>threshold)
        first=sample['ts'];last=first+sample['duration_us']
        samples.append({**sample,'group':groups[key],'native_annotation_CUDA_kernel_ordinal':ordinal,
            'native_annotation_CUDA_kernel_count':count,'CUDA_kernel_launch_correlation':api['args']['correlation'],
            'CUDA_launch_API_duration_us':api['dur'],'GPU_start_minus_CUDA_launch_API_end_us':first-api['ts']-api['dur'],
            'shared_memory_incompatible_NCCL_overlap_fraction':shared_intervals[resource_key].fraction(first,last)})
    summaries=[]
    for (old,ordinal,count),index in groups.items():
        rows=[row for row in samples if row['group']==index]
        strata={name:[r['duration_us'] for r in rows if predicate(r['NCCL_overlap_fraction'])] for name,predicate in (
            ('no_NCCL',lambda value:value<=1e-6),('full_NCCL',lambda value:value>=.95),('partial_NCCL',lambda value:1e-6<value<.95))}
        medians={name:statistics.median(values) if values else None for name,values in strata.items()}
        summaries.append({**result['groups'][old],'group':index,'samples':len(rows),
            'native_annotation_CUDA_kernel_ordinal':ordinal,'native_annotation_CUDA_kernel_count':count,
            'stratum_counts':{name:len(v) for name,v in strata.items()},'median_duration_us':medians,
            'conditional_full_over_no_NCCL':medians['full_NCCL']/medians['no_NCCL'] if medians['full_NCCL'] is not None and medians['no_NCCL'] is not None else None,
            'median_native_annotation_duration_us':statistics.median(r['native_annotation_duration_us'] for r in rows),
            'median_CPU_dispatch_duration_us':statistics.median(r['CPU_dispatch_duration_us'] for r in rows),
            'median_GPU_start_minus_CPU_dispatch_end_us':statistics.median(r['GPU_start_minus_CPU_dispatch_end_us'] for r in rows),
            'median_GPU_start_minus_CUDA_launch_API_end_us':statistics.median(r['GPU_start_minus_CUDA_launch_API_end_us'] for r in rows),
            'max_GPU_start_minus_CUDA_launch_API_end_us':max(r['GPU_start_minus_CUDA_launch_API_end_us'] for r in rows),
            'max_duration_us':max(r['duration_us'] for r in rows),'mean_duration_us':statistics.mean(r['duration_us'] for r in rows),
            'kernels_with_95percent_register_incompatible_NCCL_overlap':sum(r['register_incompatible_NCCL_overlap_fraction']>=.95 for r in rows),
            'kernels_with_95percent_shared_memory_incompatible_NCCL_overlap':sum(r['shared_memory_incompatible_NCCL_overlap_fraction']>=.95 for r in rows)})
    return {**result,'groups':summaries,'samples':samples,'shared_memory_per_SM':shared,
        'native_CUDA_kernel_launch_APIs':len(apis),'native_CUDA_GPU_kernel_launches':len(native_kernels),
        'all_native_CUDA_kernel_launch_APIs_and_GPU_kernels_correlated':True,
        'native_annotations_with_observed_GPU_kernels':len(annotation_rows),
        'native_annotation_CUDA_kernel_lowering_histogram':[dict(kernels_per_annotation=k,annotations=v) for k,v in sorted(histogram.items())],
        'lowering_scope':'M/N/K describe the entire apply annotation. CUDA kernel position and total kernel count within that annotation are separate strata; all native _C::marlin_gemm launch APIs match actual GPU kernels. Shared-byte sums are a conservative pairwise CTA exclusion check. Neither overlap nor queue latency proves a causal slowdown.'}
