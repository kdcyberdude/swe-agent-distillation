"""CPU-only causal readout of a completed two-layer selected-GPU overlap trace."""
import argparse
from collections import Counter, defaultdict
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import resource
import time

HERE = Path(__file__).resolve().parent
HELPERS = HERE / 'larger-sft-trace-readout-v1.py'


def require(value, message):
    if not value:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''): h.update(block)
    return h.hexdigest()


def helpers():
    spec = importlib.util.spec_from_file_location('retained_stream_trace_helpers', HELPERS)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def intersection(a, b, merged):
    a, b = merged(a), merged(b)
    i = j = 0; result = []
    while i < len(a) and j < len(b):
        start, stop = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if stop > start: result.append((start, stop))
        if a[i][1] <= b[j][1]: i += 1
        else: j += 1
    return result


def ownership(api, annotations):
    """Host-thread launch ancestry; never infer scope by GPU-time overlap."""
    if not api: return []
    return [a for a in annotations if a['pid'] == api['pid'] and a['tid'] == api['tid']
            and a['ts'] <= api['ts'] < a['ts'] + a['dur']]


def analyze(trace, tools):
    annotations = []; runtime = defaultdict(list); cpu = defaultdict(list)
    gpu = []; waits = []; flows = []; categories = Counter()
    started = time.monotonic()
    for index, raw in enumerate(tools.events(trace)):
        require(index < 1000000, 'Bounded trace event count exceeded')
        if index % 5000 == 0:
            require(time.monotonic()-started < 90 and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024 < 2*1024**3,
                    'CPU readout cost exceeded')
        category = raw.get('cat',''); categories[category] += 1
        if raw.get('ph') in ('s','f'):
            flows.append({k:raw[k] for k in ('name','cat','ph','id','ts','pid','tid','bp') if k in raw})
        if raw.get('ph') != 'X' or raw.get('dur',0) <= 0: continue
        event = {k:raw[k] for k in ('ts','dur','name','pid','tid') if k in raw}
        event['cat'] = category; event['args'] = raw.get('args',{})
        if category == 'user_annotation': annotations.append(event)
        elif category == 'cpu_op':
            if 'External id' in event['args']: cpu[event['args']['External id']].append(event)
        elif category in ('cuda_runtime','cuda_driver'):
            if 'correlation' in event['args']: runtime[event['args']['correlation']].append(event)
            if re.search('WaitEvent|EventRecord|Synchronize|StreamWait',event['name']): waits.append(event)
        elif category in ('kernel','gpu_memcpy','gpu_memset'): gpu.append(event)
    ROIs = [a for a in annotations if a['name'].startswith('overlap_ROI::')]
    require(len(ROIs)==1,'Require exactly one explicit ROI per trace')
    roi=ROIs[0]; bounds=[(roi['ts'],roi['ts']+roi['dur'])]
    devices={e['args'].get('device','unknown') for e in gpu}
    require(len(devices)==1 and devices != {'unknown'},'Expected one identified CUDA device')
    groups=defaultdict(list); methods=Counter(); kernel_names=Counter()
    def correlate(e):
        apis=runtime.get(e['args'].get('correlation'),[])
        preferred=[a for a in apis if a['cat']=='cuda_runtime']
        if len(preferred)==1:return preferred[0],'single CUDA runtime correlation'
        if len(apis)==1:return apis[0],'single CUDA API correlation'
        operations=cpu.get(e['args'].get('External id'),[])
        if len(operations)==1:return operations[0],'single external CPU operation'
        return None,'unattributed/ambiguous'
    for e in gpu:
        api,method=correlate(e); methods[method]+=1
        scopes=ownership(api,annotations)
        e['scope_names']=[a['name'] for a in scopes]
        e['launch_correlation_method']=method
        if api:e['API']={k:api[k] for k in ('ts','dur','name','pid','tid')}
        for scope in e['scope_names']:groups[scope].append(e)
        if e['cat']=='kernel':kernel_names[e['name']]+=1
    def times(values):return [(v['ts'],v['ts']+v['dur']) for v in values]
    def within(values):return intersection(times(values),bounds,tools.merged)
    kernels=[e for e in gpu if e['cat']=='kernel']
    nccl=[e for e in kernels if 'nccl' in e['name'].lower()]
    compute=[e for e in kernels if 'nccl' not in e['name'].lower()]
    nk,ck=within(nccl),within(compute)
    scope_report=[]
    relevant=lambda n:n.startswith(('packed_owner::','ordinary::','managed::','FSDP::'))
    for name,values in groups.items():
        if not relevant(name):continue
        ks=[e for e in values if e['cat']=='kernel']; ns=[e for e in ks if 'nccl' in e['name'].lower()]
        cs=[e for e in ks if 'nccl' not in e['name'].lower()]
        host=[a for a in annotations if a['name']==name]
        scope_report.append({'scope':name,'host_occurrences':len(host),
            'host_scope_union_us':tools.union_us(times(host)),
            'launch_owned_kernel_count':len(ks),'launch_owned_kernel_union_in_ROI_us':tools.union_us(within(ks)),
            'launch_owned_NCCL_union_in_ROI_us':tools.union_us(within(ns)),
            'launch_owned_compute_union_in_ROI_us':tools.union_us(within(cs)),
            'launch_owned_GPU_extent_us':[min(e['ts'] for e in values),max(e['ts']+e['dur'] for e in values)]})
    packed=[]
    for layer in (5,4):
        owned=groups.get(f'packed_owner::acquire_layer_{layer}',[])
        if not owned:continue
        owned_ids={id(e) for e in owned}; other=[e for e in compute if id(e) not in owned_ids]
        current_VJP=[e for e in kernels if any('::BF16_input_VJP::' in n and f'.layers.{layer}.' in n for n in e['scope_names'])]
        packed.append({'layer':layer,'acquire_launch_owned_GPU_union_us':tools.union_us(within(owned)),
            'acquire_owned_overlap_other_compute_us':tools.union_us(intersection(within(owned),within(other),tools.merged)),
            'first_acquire_owned_GPU_start_us':min(e['ts'] for e in owned),
            'last_acquire_owned_GPU_end_us':max(e['ts']+e['dur'] for e in owned),
            'first_current_native_input_VJP_GPU_start_us':min((e['ts'] for e in current_VJP),default=None),
            'scope':'Launch-owned local activity; dependency/exposure interpretation still needs CUDA wait/stream evidence.'})
    prefetch=[]
    for name,values in groups.items():
        if 'backward_prefetch' not in name:continue
        ns=[e for e in values if e['cat']=='kernel' and 'nccl' in e['name'].lower()]
        if not ns:continue
        match=re.search(r'layers\.(\d+)',name)
        actual_target=4+int(match.group(1)) if match and int(match.group(1)) in (0,1) else None
        prior_native=[e for e in compute if actual_target is not None and any(
            '::BF16_input_VJP::' in n and f'.layers.{actual_target+1}.' in n for n in e['scope_names'])]
        prefetch.append({'scope':name,'subset_actual_target_layer':actual_target,
            'launch_owned_NCCL_union_us':tools.union_us(within(ns)),
            'overlap_any_recorded_compute_us':tools.union_us(intersection(within(ns),ck,tools.merged)),
            'overlap_preceding_layer_native_input_VJP_us':tools.union_us(intersection(within(ns),within(prior_native),tools.merged)),
            'NCCL_events':[{'name':e['name'],'ts':e['ts'],'dur':e['dur'],'stream':e['args'].get('stream')} for e in ns]})
    stream=defaultdict(list)
    for e in gpu:stream[str(e['args'].get('stream','unknown'))].append(e)
    flow_counts=Counter((e.get('name'),e.get('ph')) for e in flows)
    return {'trace_sha256':digest(trace),'ROI':roi,'observed_device':next(iter(devices)),
        'categories':dict(categories),'GPU_launch_attribution_methods':dict(methods),
        'kernel_count':len(kernels),'NCCL_kernel_count':len(nccl),
        'kernel_union_in_ROI_us':tools.union_us(within(kernels)),
        'NCCL_union_in_ROI_us':tools.union_us(nk),'compute_union_in_ROI_us':tools.union_us(ck),
        'NCCL_compute_overlap_in_ROI_us':tools.union_us(intersection(nk,ck,tools.merged)),
        'NCCL_union_without_recorded_compute_overlap_us':tools.union_us(nk)-tools.union_us(intersection(nk,ck,tools.merged)),
        'activity_union_in_ROI_us':tools.union_us(within(gpu)),
        'launch_owned_scopes':scope_report,'packed_acquisition':packed,'FSDP_backward_prefetch':prefetch,
        'per_stream_activity_union_us':{s:tools.union_us(within(v)) for s,v in stream.items()},
        'runtime_event_wait_and_sync_records':waits,
        'flow_event_counts':[{'name':k[0],'ph':k[1],'count':v} for k,v in flow_counts.items()],
        'flow_event_examples':flows[:30],
        'kernel_name_counts':dict(kernel_names),
        'copy_payload_events':[e for e in gpu if e['cat']=='gpu_memcpy']}


def main(args):
    tools=helpers()
    if args.self_test:
        require(tools.union_us([(0,5),(3,8)])==8,'Union double-counted overlap')
        require(tools.union_us(intersection([(0,5),(3,8)],[(4,6),(9,10)],tools.merged))==2,'Intersection incorrect')
        a={'pid':1,'tid':2,'ts':0,'dur':10,'name':'correct'}
        require(ownership({'pid':1,'tid':2,'ts':5},[a])==[a] and not ownership({'pid':1,'tid':3,'ts':5},[a]),
                'Annotation ownership crossed host threads')
        print('CPU interval/host-thread ownership tests PASS; no GPU calls');return
    job=args.job.resolve();receipt=json.loads((job/'receipt.json').read_text())
    require(receipt['exit_code']==0 and not receipt['timed_out'],'Require terminal completed capture')
    launch=json.loads((job/'launch.json').read_text());plan=json.loads((job/'worker/plan.json').read_text())
    require(launch['uuids']==plan['UUIDs'] and plan['profile_rank']==2,'Canonical capture GPU mapping differs')
    source_pins=launch['source_sha256']
    evidence={str(job/n):digest(job/n) for n in ('receipt.json','launch.json','worker/plan.json','worker/comparison.json')}
    for path,sha256 in source_pins.items():
        archive=job/'sources'/sha256;require(archive.is_file() and digest(archive)==sha256,'Captured source archive missing/changed')
        evidence[str(archive)]=sha256
    reports=[];observed_hashes=0
    for mode in ('control','candidate'):
        for rank in range(6):
            metadata=job/'worker'/mode/f'rank{rank}.overlap.json';x=json.loads(metadata.read_text());evidence[str(metadata)]=digest(metadata)
            require(x['profiler_options']=={'record_shapes':False,'with_stack':False,'profile_memory':False},'Profiler retained tensor metadata')
            require([r['full_weight_D2H_hashes'] for r in x['ROI_records']]==([0,0,0] if mode=='control' else [13,0,0]),'ROI/warmup hash boundary changed')
            require([r['case'] for r in x['ROI_records']]==[0,1,2],'Incomplete case capture')
            if mode=='candidate':
                require(x['transport']['released'] and x['transport']['live_resident_python_aliases_after_close']==0,'Resident aliases retained')
                gs=x['transport']['gathers'];require([g['layer'] for g in gs]==[5,4]*3,'Wrong layer entries/collectives')
                require([len(g['represented_weight_sha256']) for g in gs]==[6,7,0,0,0,0],'Unexpected fullW ROI hash ledger')
                observed_hashes+=x['full_weight_D2H_hashes']
        for case,tokens in ((1,1024),(2,2047)):
            trace=job/'worker'/mode/f'rank2.case{case}.trace.json'
            analyzed=analyze(trace,tools);require(f'case{case}::T{tokens}' in analyzed['ROI']['name'],'Trace scope/token case differs')
            evidence[str(trace)]=analyzed['trace_sha256'];reports.append({'mode':mode,'case':case,'tokens':tokens,**analyzed})
    comparison=json.loads((job/'worker/comparison.json').read_text())
    require(len(comparison['comparisons'])==18,'Missing matched diagnostic case comparisons')
    report={'schema':'sft31_packed_overlap_trace_v2_independent_readout','status':'ACTUAL_DIAGNOSTIC_TRACE_READ','job':str(job),
        'profiled_physical_GPU':2,'UUID':plan['UUIDs'][2],'warmup_fullW_hashes_allranks':observed_hashes,
        'profile_ROI_fullW_hashes':0,'captures':reports,'numerical_comparison':comparison,
        'scope':'One ordinaryFSDP/current packed-owner two-layer diagnostic pair, selected process GPU2 only; profiled timings never enter performance curves.',
        'limitations':['NCCL kernel durations include waiting; union/overlap is not wire time, link throughput, achieved DRAM bandwidth, or whole-device utilization.',
            'Launch ownership follows unique CUDA correlation or externalCPUoperation and same-host-thread enclosing annotations, never GPU-time overlap; ambiguous events remain unattributed.',
            'A CPU enqueue/annotation span alone does not prove a critical CUDA dependency. Missing event handles/flow edges remain unknown; stream records are not invented dependency graphs.',
            'Compute means non-NCCL recorded kernel; background/other-process work and complete preceding-layer attention attribution are not guaranteed.',
            'Native preceding-layer VJP overlap is a limited explicitly named subset, not complete layerbackward ownership. FSDP subset layers0/1 map to actual4/5 only.',
            'Raw comparison uses retained numerical diagnostic limits; hashes/differences do not qualify or reject trainingquality. No new FP64/heldout campaign.'],
        'training_quality':'unmeasured','whole_training_dram_gb_s':None,'PCIe_wire_GB_s':None,
        'evidence_sha256':evidence,'reader_source_sha256':digest(Path(__file__)),'helpers_source_sha256':digest(HELPERS),
        'CPU_affinity':sorted(os.sched_getaffinity(0)),'CPU_peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024}
    with args.output.open('x') as stream:json.dump(report,stream,indent=2,allow_nan=False);stream.write('\n')
    print(args.output.resolve())


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--job',type=Path)
    parser.add_argument('--output',type=Path);parser.add_argument('--self-test',action='store_true')
    main(parser.parse_args())
