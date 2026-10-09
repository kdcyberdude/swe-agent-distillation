"""Bounded stdlib readout of the exact closed current all-six SFT diagnostic."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import resource
import signal
import sys
import time
from types import ModuleType, SimpleNamespace

import e2b_sft_current_avcache_causal_profile_resume_20261009_v1 as worker
import e2b_sft_critical_path_profile_readout_v3_resume_20261008 as original
import e2b_sft_av_cache_profile_readout_resume_20261008 as selected_reader

HERE, ROOT = worker.HERE, worker.ROOT
STEM = 'e2b_sft_current_avcache_causal_profile_resume_20261009'
JOB = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/ (STEM+'_all6_v1')
MF = HERE/(STEM+'_manifest_admitted_v1.json')
AP_SHA = '5d5da10696e63d47dd9497bc3f0b93d6f4f2020dede4865a691a2b436c120483'
MF_SHA = 'c3b46bd0902d3bc8e60b427056fc16e866ab9a147fc83ced0a28d8a5bde1b593'
RESULT = HERE/(STEM+'_readout_result_v1.json')
PRESPEC = HERE/(STEM+'_readout_prespec_v1.json')
PROOF = HERE/(STEM+'_readout_source_proof_v1.json')


def require(value, message):
    if not value: raise ValueError(message)


def source_derivation(source, changes):
    changed=source
    for before, after in changes:
        require(changed.count(before)==1, 'Frozen reader source seam changed')
        changed=changed.replace(before, after, 1)
    inverse=changed
    for before, after in reversed(changes):
        require(inverse.count(after)==1, 'Frozen reader inverse seam changed')
        inverse=inverse.replace(after, before, 1)
    require(inverse==source, 'Exact reader source inverse required')
    return changed


def prepared_native():
    source=Path(original.__file__).read_text()
    changed=source_derivation(source, [
        ('e2b_sft_critical_path_profile_v2_resume_20261008.py', Path(worker.__file__).name),
        ("stat().st_size for r in PROFILE_RANKS)<=2**30", "stat().st_size for r in PROFILE_RANKS)<=3*2**30")])
    namespace={'__name__':'_e2b_current_causal_closed_native','__file__':original.__file__}
    exec(compile(changed, original.__file__+':current-readout-seams','exec'), namespace)
    namespace.update(PREP=worker.PREP, ADMITTED=worker.ADMITTED, PROFILE_RANKS=tuple(range(6)),
        MANIFEST=MF, JOB=JOB, fork_source=worker.fork_source)
    source=inspect.getsource(original.admit)
    anchor="    gpu=pinned(binding['admitted_plan']);manifest=pinned(binding['manifest']);plan_contract(read(PREP),gpu)\n"
    require(source.count(anchor)==1, 'Original independent admission body anchor')
    prefix=source[:source.index(anchor)]
    after="def admit(path,rank):\n    require(Path(path).resolve()==ADMITTED and rank in PROFILE_RANKS, 'Exact closed operation/rank')\n    binding=EXACT_BINDING\n"
    admitted=source_derivation(source, [(prefix,after),
        ("stat().st_size for r in PROFILE_RANKS)<=2**30", "stat().st_size for r in PROFILE_RANKS)<=3*2**30")])
    namespace['EXACT_BINDING']=dict(preparation=dict(path=str(worker.PREP),sha256=original.sha(worker.PREP)),
        admitted_plan=dict(path=str(worker.ADMITTED),sha256=AP_SHA), manifest=dict(path=str(MF),sha256=MF_SHA), job=str(JOB))
    exec(compile(admitted, __file__+':closed-operation-admit','exec'),namespace)
    return SimpleNamespace(**namespace), dict(native_source_inverse_byte_exact=True,
        native_source_sha256=hashlib.sha256(source.encode()).hexdigest(), admission_prefix_replacement=prefix,
        admission_replacement=after, unchanged_after_admission_source_suffix=True)


def cache_check(native, gpu, runtimes):
    # AVCache is the unchanged imported class: its context witness names that
    # defining source, while the outer observer separately names the new worker.
    cache_entry=original.sha(worker.selected.__file__)
    cache_proxy=SimpleNamespace(ENTRY_SHA=cache_entry)
    code=inspect.getsource(selected_reader.selected_cache_contexts)
    namespace={**selected_reader.__dict__, 'prior':native, 'worker':SimpleNamespace(ADMITTED=worker.ADMITTED,cache=worker.selected.cache),
               'cache_reader':cache_proxy}
    exec(compile(code, __file__+':unchanged-selected-cache-contexts','exec'),namespace)
    item=dict(path=JOB,job=native.read(JOB/'job.json'),result=native.read(JOB/'worker/result.json'))
    values=namespace['selected_cache_contexts'](gpu,item,runtimes)
    function=selected_reader.cache_reader.cache_witnesses
    changed=source_derivation(inspect.getsource(function), [
        ("v['UUID']==plan['uuids'][rank]", "'GPU-'+v['UUID']==plan['uuids'][rank]"),
        ("v['wall_seconds']<=90", "v['wall_seconds']<=170"),
        ("v['original_SFT_source_forks']==0", "v['original_SFT_source_forks']==1"),
        ('len(records)==245','len(records)==70')])
    cache_namespace={**function.__globals__, 'ENTRY_SHA':cache_entry}
    exec(compile(changed,__file__+':unchanged-cache-contract','exec'),cache_namespace)
    return cache_namespace['cache_witnesses'](item,'av',gpu,AP_SHA,values,
        native.read(ROOT/'models/gemma-4-E2B-it/config.json'))


def clock_join(cpu, observer):
    intervals=[];samples=[]
    for row in observer['marks']:
        matches=[e for e in cpu if e['name']==row['label']]
        require(len(matches)==1, 'Unique actual causal clock trace label')
        event=matches[0]
        points=[c[key]/1000 for c in (row['before'],row['after'])
                for key in ('read_begin_perf_ns','read_end_perf_ns')]
        lo=max(points)-event['end']; hi=min(points)-event['start']
        intervals.append((lo,hi));samples.append(dict(stage=row['stage'],label=row['label'],
            trace_start_us=event['start'],trace_end_us=event['end'],offset_lower_us=lo,offset_upper_us=hi))
    low=max(i[0] for i in intervals);high=min(i[1] for i in intervals)
    return dict(status='CONSTANT_HOST_TRACE_OFFSET_BOUNDED' if low<=high else 'UNKNOWN_CLOCK_OFFSET_OR_DRIFT',
        offset_lower_us=low if low<=high else None,offset_upper_us=high if low<=high else None,
        offset_uncertainty_us=high-low if low<=high else None,samples=samples,
        boot_id=observer['boot_id'],scope='Same-host perf-counter conversion from actual trace labels. Constant offset intersects every bracket; failed drift intersection stays unknown.')


def observer_check(value, rank, runtime, launch):
    require(value['schema']=='e2b_current_avcache_causal_observer_v1' and value['rank']==rank
        and value['pid']==runtime['pid'] and value['boot_id']==launch['boot_id'] and value['repetition']==1
        and value['finished'] is True and value['hooks_removed'] is True
        and value['native_DDP_reduction_unchanged'] is True and value['communication_hooks_installed']==0
        and value['tensor_values_captured']==value['retained_gradient_tensor_references']==0
        and value['producer_hooks_return_same_gradient_object'] is True
        and value['synchronizations_inside_original_phases_added']==0,'Actual passive producer/clock observer identity')
    require(len(value['parameters'])==len(value['producers'])==100
        and {r['parameter_index'] for r in value['producers']}==set(range(100)), 'Full100 unique local producers')
    inventory={r['index']:r for r in value['parameters']}
    for row in value['producers']:
        p=inventory[row['parameter_index']]
        require(row['parameter_name']==p['name'] and row['shape']==p['shape'] and row['dtype']==p['dtype']
            and row['numel']==p['numel'] and row['element_size']==p['element_size']
            and math.isfinite(row['elapsed_ms_from_calibrated_origin'])
            and 0<=row['elapsed_ms_from_calibrated_origin']<=170000,'Represented local gradient metadata/event timing')
    return value


def collectives(raw):
    result=[]
    dtype_bytes={'BFloat16':2,'bfloat16':2,'torch.bfloat16':2,'Half':2,'Float':4,'Double':8,'Long':8,'Int':4,'Byte':1}
    for row in raw:
        a=row.get('args',{})
        # These are observed native profiler keys, not an inferred bucket type.
        dtype=a.get('dtype'); nelems=a.get('In msg nelems'); kind=a.get('Collective name')
        width=dtype_bytes.get(dtype); seq=a.get('Sequence number')
        result.append(dict(name=row['name'],trace_start_us=row.get('ts'),trace_duration_us=row.get('dur'),
            collective_name=kind,sequence_number=seq,dtype=dtype,in_nelems=nelems,out_nelems=a.get('Out msg nelems'),
            logical_input_payload_bytes=nelems*width if type(nelems) is int and nelems>=0 and width else None,
            process_group_name=a.get('Process Group Name'),process_group_ranks=a.get('Process Group Ranks'),
            external_id=a.get('External id'),native_args=a,
            DDP_bucket_ready_time=None,PCIe_wire_bytes=None,exposed_wire_wait_seconds=None,
            missing_fields=[k for k in ('Collective name','Sequence number','dtype','In msg nelems','Process Group Ranks') if k not in a]))
    return result


def analyze_rank(native, rank, admitted, first=None):
    gpu,receipt,rows,runtimes,trace,companion,companion_sha=first or native.admit(worker.ADMITTED,rank)
    if first is None:
        # Source/archive/trajectory/lease checks already cover all six; reuse them
        # inside this one bounded process and independently bind each rank file.
        raise ValueError('One shared all-six admission required')
    trace=JOB/f'worker/rank{rank}.trace.json'
    companion=native.read(JOB/f'worker/rank{rank}.critical-modules.json')
    require(companion['rank']==rank and companion['pid']==runtimes[rank]['pid'], 'Actual rank/module observer PID')
    observer_path=JOB/f'worker/rank{rank}.causal-observer.json'
    require(observer_path.stat().st_size<=2**20,'Original causal companion bound')
    observer=observer_check(native.read(observer_path),rank,runtimes[rank],native.read(JOB/'launch.json'))
    comms=[]
    def events():
        for row in native.trace_events(trace):
            if row.get('name')=='record_param_comms' or 'Collective name' in row.get('args',{}):
                require(len(comms)<256,'Bounded native collective metadata')
                comms.append(row)
            yield row
    cpu,kernels,runtime,flows,copies,counts=native.compact_events(events(),companion['pid'])
    clock=clock_join(cpu,observer)
    marks={r['stage']:next(e for e in cpu if e['name']==r['label']) for r in observer['marks']}
    begin=marks['forward_begin']['end'];end=marks['gradient_validation_begin']['start']
    fwd_bwd=[k for k in kernels if begin<=k['start'] and k['end']<=end]
    profile=native.causal_profile(cpu,fwd_bwd,runtime,flows,companion)
    profile['coverage']['denominator']='All raw CUDA kernel duration inside the original forward/backward domain, including NCCL and unknown kernels; checks/Adam/final-barrier are reported separately.'
    phases=[]
    boundaries=[('forward_backward',begin,end),
        ('gradient_validation_clip',marks['gradient_validation_begin']['end'],marks['optimizer_begin']['start']),
        ('optimizer',marks['optimizer_begin']['end'],marks['final_sync_begin']['start'])]
    for name,a,b in boundaries:
        actual=[k for k in kernels if a<=k['start'] and k['end']<=b]
        union=native.intervals_union([(k['start'],k['end']) for k in actual])
        phases.append(dict(scope=name,trace_begin_us=a,trace_end_us=b,interval_us=b-a,
            kernel_count=len(actual),kernel_duration_sum_us=sum(k['duration'] for k in actual),kernel_union_us=union,
            no_kernel_interval_us=max(0,b-a-union),no_kernel_interval_is_removable_CPU_cost=False))
    producers=[]
    origin=next(r for r in observer['marks'] if r['pre_forward_calibration'])
    for p in observer['producers']:
        item={**p,'GPU_ready_lower_host_us':origin['before']['read_begin_perf_ns']/1000+p['elapsed_ms_from_calibrated_origin']*1000,
            'GPU_ready_upper_host_us':origin['after']['read_end_perf_ns']/1000+p['elapsed_ms_from_calibrated_origin']*1000,
            'bucket_ready':False}
        matches=[e for e in cpu if e['name']==p['label']]
        require(len(matches)==1,'Each native local producer marker exists once in raw trace')
        producers.append(item)
    last=max(producers,key=lambda p:p['elapsed_ms_from_calibrated_origin'])
    return dict(rank=rank,trace_sha256=native.sha(trace),module_companion_sha256=native.sha(JOB/f'worker/rank{rank}.critical-modules.json'),
        causal_companion_sha256=native.sha(observer_path),profile=profile,clock=clock,local_producers=producers,
        last_observed_local_producer=last,native_collectives=collectives(comms),DDP_logging_before=observer['DDP_logging_before'],
        DDP_logging_after=observer['DDP_logging_after'],full_update_phase_scopes=phases,
        final_sync_wait_seconds_from_original_row=native.read(JOB/'worker/result.json')['per_rank'][rank]['rows'][1]['final_sync_wait_seconds'],
        final_sync_scope='Original final barrier/synchronization row; no identified wire/exposed critical contribution.',
        raw_event_counts=counts,memorycopies_and_memsets=dict(count=len(copies),duration_sum_us=sum(k['duration'] for k in copies)),
        timing_is_profiled_diagnostic=True,controlled_speed_claim=False,DRAM_bytes=None,PCIe_wire_bytes=None)


def decision(ranks):
    clocks=all(r['clock']['status']=='CONSTANT_HOST_TRACE_OFFSET_BOUNDED' for r in ranks)
    coverage=all(r['profile']['coverage']['verified_alternative_gate_pass'] for r in ranks)
    latest=[(r['rank'],r['last_observed_local_producer']) for r in ranks]
    possible=[rank for rank,p in latest if p['GPU_ready_upper_host_us']>=max(q['GPU_ready_lower_host_us'] for _,q in latest)] if clocks else None
    hot=[]
    for r in ranks:
        hot.append(dict(rank=r['rank'],architecture='SM120' if r['rank'] in (0,1,5) else 'SM89',
            attribution_coverage=r['profile']['coverage']['verified_direct_or_autograd_flow_fraction'],
            groups=r['profile']['groups'][:8],group_times_are_overlapping_diagnostic_sums=True))
    return dict(status='CURRENT_CAUSAL_EVIDENCE_WITH_GAPS' if not(clocks and coverage) else 'CURRENT_SOURCE_CLOCK_EVIDENCE_READY_FOR_STRUCTURAL_SELECTION',
        crossrank_clock_brackets_verified=clocks,original95_forward_backward_coverage_all6_pass=coverage,
        possible_last_observed_local_gradient_ranks=possible,
        exact_complete_update_critical_rank=None,native_DDP_bucket_ready_join_complete=False,
        removable_exposed_compute_fraction=None,removable_exposed_communication_fraction=None,
        next_prepared_decision='Use actual last-local-producer family plus source-attributed current compute to select an architecture-specific attention replay/layout/residency candidate; repair unresolved producer/collective/95% coverage joins before a strict critical-path claim.',
        hot_group_shortlist=hot,
        conditional_same_scope_gain_requirements=[dict(target_speedup=s,required_removable_fraction=1-1/s,
            required_fraction_scope='Conditional same wall interval with remainder fixed, zero-cost removal of exposed work; not an achieved or predicted recipe gain.') for s in (1.5,2.0)],
        current_profiler_gain=None,time_to_equivalent_quality=None,hardware_limit=False)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',action='store_true')
    parser.add_argument('--output',type=Path,default=RESULT);args=parser.parse_args()
    if not args.run:
        print('{"status":"DEFAULT_OFF","framework_imports":0,"GPU_calls":0,"trace_reads":0}');return
    require(args.output.resolve()==RESULT and not args.output.exists(),'Exact append-only result path')
    require(sorted(os.sched_getaffinity(0))==[45] and not os.environ.get('CUDA_VISIBLE_DEVICES'),'Assigned CPU45/noGPU route')
    resource.setrlimit(resource.RLIMIT_AS,(2*2**30,2*2**30))
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('180s all-rank CPU readout bound')))
    signal.setitimer(signal.ITIMER_REAL,180);began=time.monotonic()
    output=dict(schema='e2b_current_avcache_causal_closed_readout_v1',status='INCOMPLETE',refreshed_utc=datetime.now(timezone.utc).isoformat(),
        operation=dict(job=str(JOB),admitted_plan_sha256=AP_SHA,manifest_sha256=MF_SHA),
        reader_sha256=original.sha(__file__),prespec_sha256=original.sha(PRESPEC),source_proof_sha256=original.sha(PROOF),
        framework_imports=0,GPU_calls=0,controlled_performance=False,quality_claim=False,hardware_limit=False)
    try:
        require(original.sha(worker.ADMITTED)==AP_SHA and original.sha(MF)==MF_SHA,'Frozen actual GPU AP/MF identities')
        native,derivations=prepared_native();first=native.admit(worker.ADMITTED,0)
        cache=cache_check(native,first[0],first[3])
        ranks=[analyze_rank(native,rank,None,first) for rank in range(6)]
        output.update(status='CLOSED_CURRENT_PROFILE_READOUT_RETAINED',reader_source_derivations=derivations,
            GPU_receipt=first[1],all12_original_loss_preclip_full_gradient_rows_exact=first[2],
            all6_runtime_lease_UUID_source_guards_pass=True,current_all6_cache_witnesses=cache,
            ranks=ranks,next_decision=decision(ranks))
    except BaseException as exc:
        output.update(status='RETAINED_READOUT_FAILURE',first_failure=dict(type=type(exc).__name__,message=str(exc)))
    output['CPU_resources']=dict(affinity=sorted(os.sched_getaffinity(0)),math_threads=1,seconds=time.monotonic()-began,
        peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,max_RAM_GiB=2,time_limit_seconds=180)
    with args.output.open('x') as stream:json.dump(output,stream,indent=2,allow_nan=False);stream.write('\n')
    print(json.dumps(dict(status=output['status'],first_failure=output.get('first_failure'),CPU_resources=output['CPU_resources'])))
    return 0 if output['status']=='CLOSED_CURRENT_PROFILE_READOUT_RETAINED' else 1


if __name__=='__main__':
    raise SystemExit(main())
