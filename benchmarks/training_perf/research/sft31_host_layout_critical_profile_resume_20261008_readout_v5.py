"""Held CPU-only full-update qualification, then one bounded rank trace per call."""
import argparse
from collections import Counter, defaultdict
import hashlib
import importlib.util
import inspect
import json
import math
import os
from pathlib import Path
import resource
import signal
import time
import types

import sft31_host_layout_critical_profile_resume_20261008_worker_v3 as worker
import e2b_sft_critical_path_profile_readout_v3_resume_20261008 as causal

HERE, STEM = worker.HERE, worker.STEM
ROOT, require, sha = worker.ROOT, worker.require, worker.sha
spec = importlib.util.spec_from_file_location('original_mapped_hot7_reader', HERE/'sft31-native-packed-backward-resume-20261008-host-layout-training-readout-v3.py')
host = importlib.util.module_from_spec(spec); spec.loader.exec_module(host)
basis = host.prior
CPU_PREP, CPU_AP = HERE/(STEM+'readout-preparation-v5.json'), HERE/(STEM+'readout-admitted-plan-v5.json')
QUALIFIED = HERE/(STEM+'qualification-result-v3.json')
MANIFEST = HERE/(STEM+'manifest-v3.json')
JOB = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/worker.LABEL


def read(path): return json.loads(Path(path).read_text())


def binding(mode):
    require(mode == 'retain', 'Single current mapped profile; no fabricated control')
    return {'preparation':str(worker.PREP),'admitted_plan':str(worker.ADMITTED),
            'manifest':str(MANIFEST),'job':str(JOB)}


def configure():
    basis.expected_binding = binding
    routes = tuple(r for r in host.ACTUAL_JOB_ROUTES if 'performance' not in r[1])
    basis.worker = worker.host
    basis.actual_job = worker.host.routed(host.RAW_ACTUAL_JOB,routes,vars(basis))[0]
    # Keep the original per-rank/full-payload admission body. Remove only pair aggregation.
    source = inspect.getsource(host.RAW_PAIR)
    source = source[:source.index('    protected = ')]
    routes = (("for arm in ('control','retain'):","for arm in ('retain',):",1),
        ("mf['timeout_seconds'] == 360","mf['timeout_seconds'] == 570",1),
        ("rows[1]['profiled'] is (rank == 2)","rows[1]['profiled'] is True",1),
        ("runtime['stats']['maximum_live_packed_bytes'] <= 306561024","runtime['stats']['maximum_native_current_layer_bytes'] <= 306561024",1))
    for a,b,n in routes:
        require(source.count(a)==n, 'Exact original full-state extraction seam');source=source.replace(a,b,n)
    source += "    return {'arms':arms}\n"
    scope=dict(vars(basis));exec(compile(source,__file__+':original_single_complete_update','exec'),scope)
    return scope['pair']


def qualify():
    result = configure()({'retain':binding('retain')})
    operation = result['arms']['retain']; plan=read(worker.ADMITTED); launch=read(JOB/'launch.json')
    # Reuse the original strict mapped-cache ledger and actual seven-lock ancestor body.
    hot_source=inspect.getsource(host.hot7_actual_contract).replace("for arm in ('control', 'retain'):","for arm in ('retain',):",1)
    scope={**vars(host),'prior':basis,'worker':worker.host};exec(compile(hot_source,__file__+':original_hot7_ledger','exec'),scope)
    scope['hot7_actual_contract'](result,{'retain':binding('retain')})
    aliases={'SOURCE_SHA':worker.host.SOURCE_SHA,'LEASE_SHA':worker.host.LEASE_SHA,'ORIGINAL_QUEUED':worker.host.ORIGINAL_QUEUED,
        'routed':worker.host.routed,'lease':worker.host.lease}
    for k,v in aliases.items():setattr(worker,k,v)
    check=types.FunctionType(host.ancestor_contract.__code__,{**host.ancestor_contract.__globals__,'worker':worker,'prior':basis})
    companions=[];witnesses=[]
    for rank,item in enumerate(operation['ranks']):
        startup=read(JOB/'worker'/f'lease-startup-rank{rank}.json');runtime=item['runtime'];value=startup['queue_ancestor_lease_witness']
        require(runtime['queue_ancestor_lease_witness']==value and runtime['source_sha256']==plan['source_sha256'], 'Same actual runtime/startup sources')
        check(value,startup,rank,'retain',plan,read(MANIFEST),JOB,launch);witnesses.append(value)
        companion=read(JOB/'worker'/f'rank{rank}.critical-modules.json');trace=JOB/'worker'/f'rank{rank}.trace.json'
        require(companion['rank']==rank and companion['pid']==startup['rank_PID'] and companion['schema']=='sft31_complete_update_scalar_sources_v1'
            and companion['executed_source_fork_sha256']==plan['executed_source_fork_sha256'] and companion['original_methods_restored'] is True
            and companion['tensor_values_captured']==companion['tensor_references_retained']==0 and companion['annotation_selector']==worker.ANNOTATION_SELECTOR
            and companion['trace_bytes']==trace.stat().st_size<=512*2**20, 'Actual complete restored bounded scalar observer')
        require(all(companion[k] is False for k in ('record_shapes','with_stack','profile_memory','FunctionEvent_decoding','key_averages_table')),
                'No tensor/stack/table profiler expansion')
        mlps = [item for item in companion['module_properties'] if item['module_class'] == worker.MLP_CLASS]
        require(len(mlps) == 60 and {item['module_name'] for item in mlps} == set(worker.MLP_NAMES),
                'Actual scalar companion covers all sixty pinned RecomputedMLP paths')
        companions.append({'rank':rank,'path':str(JOB/'worker'/f'rank{rank}.critical-modules.json'),
            'sha256':sha(JOB/'worker'/f'rank{rank}.critical-modules.json'),'trace_bytes':trace.stat().st_size})
    require(len({w['rank_PID'] for w in witnesses})==6 and len({(w['launch_PID'],w['launch_start_ticks'],w['boot_id']) for w in witnesses})==1
        and all(w['lease_descriptors']==witnesses[0]['lease_descriptors'] for w in witnesses),'Six real ranks/one source-bound exclusive owner')
    require(sum(x['trace_bytes'] for x in companions)<=3*2**30, 'All-six raw trace bound')
    return {'status':'ONE_ACTUAL_MAPPED_FULL_UPDATE_PROFILE_QUALIFIED','GPU_plan_SHA':sha(worker.ADMITTED),'GPU_manifest_SHA':sha(MANIFEST),
        'receipt_SHA':sha(JOB/'receipt.json'),'result_SHA':sha(JOB/'worker/result.json'),'operation':operation,'companions':companions,
        'all_original_source_archive_state_cache_lease_gates_pass':True,'controlled_performance_or_quality_claim':False}


def parsed_functions():
    compact=inspect.getsource(causal.compact_events).replace('<=500000','<=2000000',1)
    compact=compact.replace("stream=args.get('stream'))", "stream=args.get('stream'),bytes=args.get('bytes'))",1)
    joined=inspect.getsource(causal.causal_profile).replace('E2B/critical/','SFT31/critical/')
    require(inspect.getsource(worker.install).count("require(len(calls) < 16384") == 1, 'Exact pinned large observer call cap')
    require(joined.count('len(calls)<=4096') == 1, 'Unique original E2B call cap seam')
    joined=joined.replace('len(calls)<=4096', 'len(calls)<=16384', 1)
    scope={**vars(causal),'PROFILE_RANKS':tuple(range(6))}
    exec(compile(compact+'\n'+joined,__file__+':original_explicit_flow_and_strict_coverage','exec'),scope)
    return scope


def merged(intervals):
    result=[]
    for a,b in sorted(intervals):
        if result and a<=result[-1][1]:result[-1]=(result[-1][0],max(b,result[-1][1]))
        else:result.append((a,b))
    return result


def intersection(a,b):
    left,right=merged(a),merged(b);i=j=0;overlap=[]
    while i<len(left) and j<len(right):
        x,y=left[i];u,v=right[j];start,stop=max(x,u),min(y,v)
        if start<stop:overlap.append((start,stop))
        if y<=v:i+=1
        else:j+=1
    return causal.intervals_union(overlap)


def exposed_timeline(cpu,kernels,runtime,copies,companion):
    full=[e for e in cpu if e['name']=='SFT31/complete_update'];require(len(full)==1,'Exactly one complete-update source interval')
    a,b=full[0]['start'],full[0]['end'];window=[(a,b)]
    def spans(items):return [(max(a,e['start']),min(b,e['end'])) for e in items if max(a,e['start'])<min(b,e['end'])]
    compute=spans([e for e in kernels if 'nccl' not in e['name'].lower()]);nccl=spans([e for e in kernels if 'nccl' in e['name'].lower()])
    mem=spans(copies);busy=merged(compute+nccl+mem);idle=[];left=a
    for u,v in busy:
        if left<u:idle.append((left,u))
        left=max(left,v)
    if left<b:idle.append((left,b))
    named={c['label']:c for c in companion['module_calls']}
    layout=spans([e for e in cpu if named.get(e['name'],{}).get('module_class')=='native._cpu_input_layout'])
    prepared=spans([e for e in cpu if named.get(e['name'],{}).get('module_class')=='native._native_prepared'])
    waits=spans([e for e in runtime if 'Synchronize' in e['name']])
    phases={}
    for name in ('SFT/forward','SFT/backward','SFT31/gradient_validation_clip','SFT31/norm_all_reduce','SFT/optimizer','SFT31/final_sync'):
        p=spans([e for e in cpu if e['name']==name]);phases[name]={'CPU_source_union_us':causal.intervals_union(p),
            'GPU_idle_overlap_us':intersection(p,idle),'compute_overlap_us':intersection(p,compute),'NCCL_overlap_us':intersection(p,nccl),'copy_overlap_us':intersection(p,mem)}
    return {'complete_update_trace_us':b-a,'GPU_compute_union_us':causal.intervals_union(compute),'GPU_NCCL_union_us':causal.intervals_union(nccl),
        'GPU_copy_memset_union_us':causal.intervals_union(mem),'GPU_busy_union_us':causal.intervals_union(busy),'GPU_idle_union_us':causal.intervals_union(idle),
        'CPU_layout_union_us':causal.intervals_union(layout),'CPU_prepare_union_us':causal.intervals_union(prepared),
        'GPU_idle_overlap_CPU_layout_us':intersection(idle,layout),'GPU_idle_overlap_CPU_prepare_us':intersection(idle,prepared),
        'CPU_CUDA_sync_union_us':causal.intervals_union(waits),'GPU_idle_overlap_CPU_CUDA_sync_us':intersection(idle,waits),'phases':phases,
        'limits':'Per-rank timestamp domain; temporal overlaps describe exposed intervals, not causal counterfactual speedups. NCCL names are executed kernel diagnostics, not PCIe wire or riser utilization.'}


def trace(rank, qualified_sha):
    require(qualified_sha and sha(QUALIFIED)==qualified_sha,'Exact already-earned CPU qualification pin')
    q=read(QUALIFIED);require(q['status']=='ONE_ACTUAL_MAPPED_FULL_UPDATE_PROFILE_QUALIFIED'
        and q['GPU_plan_SHA']==sha(worker.ADMITTED) and q['GPU_manifest_SHA']==sha(MANIFEST)
        and q['receipt_SHA']==sha(JOB/'receipt.json') and q['result_SHA']==sha(JOB/'worker/result.json'), 'Same actual qualified operation')
    c=q['companions'][rank];require(c['rank']==rank and sha(c['path'])==c['sha256'],'Exact current scalar companion')
    companion=read(c['path']);path=JOB/'worker'/f'rank{rank}.trace.json';require(path.stat().st_size==c['trace_bytes'],'Whole admitted trace size')
    scope=parsed_functions();scope['CLASSES']={x['module_class'] for x in companion['module_calls']}
    cpu,kernels,runtime,flows,copies,counts=scope['compact_events'](causal.trace_events(path),companion['pid'])
    profile=scope['causal_profile'](cpu,kernels,runtime,flows,companion)
    row=q['operation']['ranks'][rank]['rows'][1];before=q['operation']['ranks'][rank]['rows'][0]['native_prepared_cache_observation']['hot_layer_retention']
    after=row['native_prepared_cache_observation']['hot_layer_retention']
    return {'status':'QUALIFIED_SINGLE_RANK_COMPLETE_UPDATE_TRACE_ASSESSED','rank':rank,'qualification_SHA':qualified_sha,'trace_SHA':sha(path),
        'raw_event_counts':counts,'source_profile':profile,'timeline':exposed_timeline(cpu,kernels,runtime,copies,companion),
        'useful_FLOPs':row['useful_model_training_flops_estimate'],'useful_FLOPs_scope':'Original row estimate; excludes checkpoint recomputation/optimizer/scalars and is not hardware instruction counting.',
        'logical_packed_H2D_input_bytes':after['logical_H2D_input_bytes']-before['logical_H2D_input_bytes'],
        'raw_copy_bytes_known':sum(e['bytes'] for e in copies if type(e['bytes']) is int and e['bytes']>=0),
        'raw_copy_bytes_unknown_event_count':sum(type(e['bytes']) is not int for e in copies),
        'copy_bytes_scope':'All profiler memcpy/memset directions; activation/dense/checkpoint/packed traffic is mixed. Logical packed uploads and raw copies are separate; no direct wire/DRAM saturation claim.',
        'strict95_and_verified_flow95_gates_separate':True,'hardware_limit_or_quality_claim':False,'automatic_promotion':False}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',action='store_true');p.add_argument('--phase',choices=('qualify','trace'))
    p.add_argument('--plan',type=Path);p.add_argument('--rank',type=int,choices=range(6));p.add_argument('--qualified-sha');p.add_argument('--output',type=Path);a=p.parse_args()
    if not a.run:print('{"status":"DEFAULT_OFF","GPU_framework_calls":0}');return
    require(a.plan==CPU_AP and a.phase and a.output and not a.output.exists() and len(os.sched_getaffinity(0))==1
        and not os.environ.get('CUDA_VISIBLE_DEVICES') and all(os.environ.get(k)=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')), 'Explicit owned CPU1/math1/noCUDA append-only readout')
    resource.setrlimit(resource.RLIMIT_AS,(2*2**30,2*2**30));signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('CPU110s')));signal.alarm(110)
    prep,plan=read(CPU_PREP),read(CPU_AP);review=plan['root_source_admission']
    require(prep['default_off'] is True and prep['dispatch_allowed'] is False and plan['default_off'] is False and plan['dispatch_allowed'] is True
        and set(plan)-set(prep)=={'root_source_admission'},'Explicit original CPU root admission')
    require(all(plan[k]==v for k,v in prep.items() if k not in ('default_off','dispatch_allowed','source_sha256','operation')),'Protected CPU recipe')
    require(plan['operation']==binding('retain') and sha(review['path'])==review['sha256'], 'Exact actual single GPU/root binding')
    require(plan['source_sha256']=={**prep['source_sha256'],str(CPU_PREP):sha(CPU_PREP),review['path']:review['sha256'],
        str(worker.ADMITTED):sha(worker.ADMITTED),str(MANIFEST):sha(MANIFEST)},'Exact CPU/root/actual GPU source closure')
    for path,digest in plan['source_sha256'].items():require(sha(path)==digest,'Exact source/fixture bytes')
    require(a.output==(QUALIFIED if a.phase=='qualify' else HERE/(STEM+f'rank{a.rank}-result-v5.json')), 'Exact fresh phase result path')
    began=time.monotonic();result=qualify() if a.phase=='qualify' else trace(a.rank,a.qualified_sha)
    result['CPU_resources']={'affinity':sorted(os.sched_getaffinity(0)),'math_threads':1,'seconds':time.monotonic()-began,
        'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,'GPU_framework_calls':0}
    require(result['CPU_resources']['peak_RSS_bytes']<=2*2**30,'Original2GiB RSS bound')
    with a.output.open('x') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')


if __name__=='__main__':main()
