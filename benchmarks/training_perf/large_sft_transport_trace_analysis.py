"""Shape-correlated Marlin/NCCL trace strata; correlation never proves causality."""
import argparse
from bisect import bisect_right
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import re
import statistics

LABEL=re.compile(r'SFT_Marlin\[L=(\d+),M=(\d+),N=(\d+),K=(\d+),stem=([^\]]+)\]')
ROWS={1024,396,357,468,398,334,413}


def sha(path):
    with Path(path).open('rb') as file:return hashlib.file_digest(file,'sha256').hexdigest()


class Intervals:
    def __init__(self,rows):
        merged=[]
        for first,last in sorted(rows):
            assert math.isfinite(first) and math.isfinite(last) and first<last
            if merged and first<=merged[-1][1]:merged[-1][1]=max(last,merged[-1][1])
            else:merged.append([first,last])
        self.rows=merged;self.starts=[row[0] for row in merged];self.prefix=[];total=0
        for first,last in merged:self.prefix.append(total);total+=last-first

    def until(self,point):
        index=bisect_right(self.starts,point)-1
        if index<0:return 0.
        first,last=self.rows[index]
        return self.prefix[index]+max(0.,min(point,last)-first)

    def fraction(self,first,last):
        assert first<last
        overlap=self.until(last)-self.until(first)
        assert -1e-3<=overlap<=last-first+1e-3
        return max(0.,min(1.,overlap/(last-first)))


def bounds(row):
    first,last=row['ts'],row['ts']+row['dur']
    assert math.isfinite(first) and math.isfinite(last) and row['dur']>0
    return first,last


def registers(row):
    args=row['args'];block=args['block'];count=args['registers per thread']
    assert len(block)==3 and all(type(n) is int and n>0 for n in block) and count>0
    # A lower bound needs no architecture-specific register-allocation rounding.
    return math.prod(block)*count


def activity_budget(kernels,copies):
    all_bounds=[bounds(row) for row in kernels+copies]
    first=min(row[0] for row in all_bounds);last=max(row[1] for row in all_bounds)
    union=lambda rows:Intervals(bounds(row) for row in rows).fraction(first,last)*(last-first)/1e6
    grouped=defaultdict(list)
    for row in kernels:
        if 'nccl' not in row['name'].lower():
            a=row['args'];grouped[row['name'],tuple(a['grid']),tuple(a['block'])].append(row['dur'])
    top=sorted(grouped.items(),key=lambda item:sum(item[1]),reverse=True)[:40]
    return dict(activity_envelope_seconds=(last-first)/1e6,kernel_union_seconds=union(kernels),
        memcpy_union_seconds=union(copies),kernel_and_memcpy_union_seconds=union(kernels+copies),
        summed_kernel_seconds_overlaps_are_not_additive=sum(row['dur'] for row in kernels)/1e6,
        top_non_NCCL_launch_strata=[dict(kernel=key[0],grid=key[1],block=key[2],calls=len(values),
            summed_seconds=sum(values)/1e6,median_us=statistics.median(values)) for key,values in top],
        scope='Descriptive activity envelope/union and time sums only. Coarse launch strata can mix shapes; sums overlap across streams. Busy or polling intervals earn no useful work or MFU credit.')


def analyze(trace,rank,layers,expected_annotations=None):
    device=next(row for row in trace['deviceProperties'] if row['id']==rank)
    events=[row for row in trace['traceEvents'] if row.get('ph')=='X']
    kernels=[row for row in events if row.get('cat')=='kernel']
    assert kernels and all(row['args']['device']==rank for row in kernels),'Foreign device in rank trace'
    annotations=defaultdict(list);annotation_count=0
    for row in events:
        if row.get('cat')!='user_annotation':continue
        match=LABEL.fullmatch(row.get('name',''))
        if not match:continue
        layer,m,n,k=map(int,match.groups()[:4]);stem=match.group(5)
        assert layer in layers and m in ROWS and n>0 and k>0 and n%64==k%64==0
        bounds(row);annotations[row['pid'],row['tid']].append((row,dict(layer=layer,M=m,N=n,K=k,stem=stem,
            annotation_duration_us=row['dur'])))
        annotation_count+=1
    if expected_annotations is not None:assert annotation_count==expected_annotations,'Annotation receipt differs'
    for rows in annotations.values():
        rows.sort(key=lambda pair:pair[0]['ts'])
        assert all(bounds(a[0])[1]<=bounds(b[0])[0]+1e-3 for a,b in zip(rows,rows[1:])),'Ambiguous nested native annotations'
    dispatches={};annotation_starts={key:[row['ts'] for row,_ in rows] for key,rows in annotations.items()}
    for row in events:
        if row.get('cat')!='cpu_op' or row.get('name')!='_C::marlin_gemm':continue
        external=row['args']['External id'];assert external not in dispatches
        first,last=bounds(row);key=row['pid'],row['tid'];rows=annotations.get(key,[])
        index=bisect_right(annotation_starts.get(key,[]),first)-1
        tag=None
        if index>=0 and first>=rows[index][0]['ts']-1e-3 and last<=bounds(rows[index][0])[1]+1e-3:
            tag=rows[index][1]
        dispatches[external]=(row,tag)
    marlin=[row for row in kernels if 'marlin::Marlin' in row['name']]
    network=[row for row in kernels if 'nccl' in row['name'].lower()]
    copies=[row for row in events if row.get('cat')=='gpu_memcpy']
    assert all(row['args']['device']==rank for row in copies)
    networks={};incompatible={};copy_union=Intervals(bounds(row) for row in copies)
    groups={};samples=[];unmatched=[];matched_dispatches=set()
    for row in marlin:
        first,last=bounds(row);args=row['args'];external=args.get('External id')
        dispatch=dispatches.get(external)
        if dispatch is None or dispatch[1] is None:
            unmatched.append(dict(external_id=external,ts=first,kernel=row['name'],reason='Missing native CPU dispatch or enclosing shape annotation'))
            continue
        cpu,tag=dispatch;matched_dispatches.add(external);stream=args['stream'];raw_registers=registers(row)
        if stream not in networks:
            networks[stream]=Intervals(bounds(x) for x in network if x['args']['stream']!=stream)
        threshold=device['regsPerMultiprocessor']-raw_registers;key=stream,threshold
        if key not in incompatible:
            incompatible[key]=Intervals(bounds(x) for x in network if x['args']['stream']!=stream and registers(x)>threshold)
        shape=(tag['layer'],tag['M'],tag['N'],tag['K'],tag['stem'],row['name'],tuple(args['grid']),tuple(args['block']),
            args['registers per thread'],args['shared memory'])
        if shape not in groups:groups[shape]=len(groups)
        samples.append(dict(group=groups[shape],external_id=external,ts=first,duration_us=row['dur'],stream=stream,
            native_annotation_duration_us=tag['annotation_duration_us'],CPU_dispatch_duration_us=cpu['dur'],
            GPU_start_minus_CPU_dispatch_start_us=first-cpu['ts'],GPU_start_minus_CPU_dispatch_end_us=first-bounds(cpu)[1],
            NCCL_overlap_fraction=networks[stream].fraction(first,last),memcpy_overlap_fraction=copy_union.fraction(first,last),
            register_incompatible_NCCL_overlap_fraction=incompatible[key].fraction(first,last)))
    summaries=[]
    for shape,index in groups.items():
        selected=[row for row in samples if row['group']==index]
        strata={name:[row['duration_us'] for row in selected if condition(row)] for name,condition in (
            ('no_NCCL',lambda row:row['NCCL_overlap_fraction']<=1e-6),
            ('full_NCCL',lambda row:row['NCCL_overlap_fraction']>=.95),
            ('partial_NCCL',lambda row:1e-6<row['NCCL_overlap_fraction']<.95))}
        medians={name:statistics.median(values) if values else None for name,values in strata.items()}
        layer,m,n,k,stem,kernel,grid,block,regs,shared=shape
        summaries.append(dict(group=index,layer=layer,M=m,N=n,K=k,stem=stem,kernel=kernel,grid=grid,block=block,
            registers_per_thread=regs,shared_memory=shared,samples=len(selected),stratum_counts={name:len(v) for name,v in strata.items()},
            median_native_annotation_duration_us=statistics.median(row['native_annotation_duration_us'] for row in selected),
            median_CPU_dispatch_duration_us=statistics.median(row['CPU_dispatch_duration_us'] for row in selected),
            median_GPU_start_minus_CPU_dispatch_end_us=statistics.median(row['GPU_start_minus_CPU_dispatch_end_us'] for row in selected),
            median_duration_us=medians,conditional_full_over_no_NCCL=(medians['full_NCCL']/medians['no_NCCL']
                if medians['full_NCCL'] is not None and medians['no_NCCL'] is not None else None),
            nominal_waves_full_device=math.ceil(math.prod(grid)/device['numSms']),
            hypothetical_waves_one_SM_unavailable=math.ceil(math.prod(grid)/(device['numSms']-1)),
            kernels_with_95percent_register_incompatible_NCCL_overlap=sum(row['register_incompatible_NCCL_overlap_fraction']>=.95 for row in selected)))
    network_shapes=defaultdict(int)
    for row in network:
        a=row['args'];network_shapes[row['name'],tuple(a['grid']),tuple(a['block']),a['registers per thread']]+=1
    annotated_dispatches={id(tag) for _,tag in dispatches.values() if tag is not None}
    return dict(rank=rank,device_name=device['name'],SMs=device['numSms'],registers_per_SM=device['regsPerMultiprocessor'],
        native_annotation_calls=annotation_count,native_CPU_dispatches=len(dispatches),CUDA_Marlin_kernels=len(marlin),
        matched_CUDA_Marlin_kernels=len(samples),unmatched_CUDA_Marlin_kernels=unmatched,
        native_CPU_dispatches_without_correlated_Marlin=len(set(dispatches)-matched_dispatches),
        all_native_CPU_dispatches_have_correlated_Marlin=bool(dispatches) and set(dispatches)<=matched_dispatches,
        native_annotations_without_CPU_dispatch=annotation_count-len(annotated_dispatches),
        all_Marlin_shapes_correlated=bool(marlin) and not unmatched,
        NCCL_kernels=len(network),memcpy_records=len(copies),
        activity_budget=activity_budget(kernels,copies),
        NCCL_launch_shapes=[dict(name=key[0],grid=key[1],block=key[2],registers_per_thread=key[3],calls=value) for key,value in network_shapes.items()],
        groups=summaries,samples=samples,
        matched_hardware_covariates_available=False,causal_slowdown_proven=False,MFU_qualified=False,
        scope='Same-layer/MNK/stem/kernel/launch strata only. GPU times are microseconds in the CUPTI trace clock; CPU boundary deltas describe enqueue-to-start timing, not its cause. Register sums are conservative lower bounds; actual CTA residency and hypothetical wave counts are not measured. NCCL and copy overlap remain confounded with clocks/launch/cache state. A controlled intervention is required.')


def analyze_job(directory,model_readout):
    report=json.loads(Path(model_readout).read_text());job_path=directory/'job.json'
    assert report['passed'] and report['timing_excluded_from_speed_promotion']
    reference=report['records']['job'];assert Path(reference['path']).resolve()==job_path.resolve() and sha(job_path)==reference['sha256']
    job=json.loads(job_path.read_text());plan_path=job['command'][job['command'].index('--plan')+1]
    assert sha(plan_path)==job['source_sha256'][plan_path];plan=json.loads(Path(plan_path).read_text());analyses=[]
    for trace in report['transport_kernel_traces']:
        rank=trace['rank'];assert rank in (1,3) and sha(trace['path'])==trace['sha256']
        _,first,last=next(row for row in plan['token_stages'] if row[0]==rank)
        with Path(trace['path']).open() as file:value=analyze(json.load(file),rank,range(first,last),trace['native_forward_annotation_calls'])
        analyses.append(dict(trace=trace,analysis=value))
    assert [row['trace']['rank'] for row in analyses]==[1,3]
    return dict(schema='large_sft_resident_transport_trace_analysis_v1',model_readout=dict(path=str(model_readout),sha256=sha(model_readout)),
        source=dict(path=str(Path(__file__).absolute()),sha256=sha(__file__)),ranks=analyses,
        causal_slowdown_proven=False,speed_promoted=False,MFU_qualified=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job-directory',type=Path,required=True);parser.add_argument('--model-readout',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    result=analyze_job(args.job_directory,args.model_readout)
    with args.output.open('x') as file:file.write(json.dumps(result,indent=2,allow_nan=False)+'\n')
