"""Default-off bounded CPU audit retaining the first actual counter-permission failure."""
import argparse
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time

import e2b_attention_bmm_alignment_resume_20261008_compensated_batch_grouped_ncu_readout_v1 as previous

original,HERE,ROOT,worker,JOB = previous.original,previous.HERE,previous.ROOT,previous.worker,previous.JOB
PREFIX = worker.PREFIX+'failure-CPU-'
PREP = HERE/(PREFIX+'preparation-v1.json')


def plan_contract(prep,plan):
    original.require(prep['default_off'] is True and prep['dispatch_allowed'] is False
        and plan['default_off'] is False and plan['dispatch_allowed'] is True and plan['hold_reason'] is None
        and set(plan)-set(prep) == {'root_source_admission'},'Explicit root CPU failure-audit admission')
    for key,value in prep.items():
        if key not in ('default_off','dispatch_allowed','hold_reason','source_sha256'):
            original.require(plan[key] == value,'Protected failure-audit contract: '+key)
    original.require(all(plan['source_sha256'].get(p) == h for p,h in prep['source_sha256'].items()),'No prepared failure source omitted')
    link = plan['root_source_admission']
    original.require(set(link) == {'path','sha256'} and plan['source_sha256'].get(link['path']) == link['sha256'],'Pinned root CPU review')


def assess(plan_path,output):
    began = time.monotonic()
    resource.setrlimit(resource.RLIMIT_AS,(2**30,2**30))
    signal.signal(signal.SIGALRM,lambda *_: (_ for _ in ()).throw(TimeoutError('NCU failure audit120s')))
    signal.setitimer(signal.ITIMER_REAL,120)
    require,read,sha = original.require,original.read,original.sha
    plan = read(plan_path)
    plan_contract(read(PREP),plan)
    require(len(os.sched_getaffinity(0)) == 1 and os.environ.get('CUDA_VISIBLE_DEVICES') == ''
        and all(os.environ.get(k) == '1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')),'One CPU/math1/emptyCUDA')
    require(Path(sys.executable).resolve() == Path(plan['executable']['path']).resolve()
        and sha(plan['executable']['path']) == plan['executable']['sha256'],'Pinned existing venv')
    for path,digest in plan['source_sha256'].items():require(sha(path) == digest,'Frozen failure input/source')
    ap,mf = [Path(plan[key]['path']) for key in ('GPU_plan','GPU_manifest')]
    gpu_plan,manifest = read(ap),read(mf)
    receipt,launch = read(JOB/'receipt.json'),read(JOB/'launch.json')
    outer,runtime = read(JOB/'worker/profile-worker-receipt.json'),read(JOB/'worker/application/operation-result.json')
    require(receipt['exit_code'] == 1 and receipt['reason'] == 'completed' and not receipt['timed_out']
        and not receipt.get('resource_violation') and 0 < receipt['wall_seconds'] <= 150
        and outer['completed'] is False and outer['exit_code'] == 1 and outer['error']['type'] == 'ValueError'
        and runtime['completed'] is True and runtime['error'] is None,'Actual first permission failure with completed instrumented child')
    worker.plan_contract(read(worker.PREP),gpu_plan)
    command = [str(ROOT/'benchmarks/.venv/bin/python'),str(Path(worker.__file__)),'--run','--plan',str(ap),'--output',str(JOB/'worker')]
    require(receipt['command'] == launch['command'] == command and manifest['command'] == command[:-1]+['{output}']
        and receipt['gpus'] == launch['gpus'] == manifest['gpus'] == [1] and launch['uuids'] == [worker.UUID]
        and read(JOB/'job.json') == manifest and launch['job_sha256'] == sha(mf)
        and launch['source_sha256'] == manifest['source_sha256']
        and manifest['source_sha256'] == {**gpu_plan['source_sha256'],str(ap):sha(ap)},'Exact failed G1 command/source declaration')
    for digest in set(manifest['source_sha256'].values()):require(sha(JOB/'sources'/digest) == digest,'Archived failed-worker source/input closure')
    require(read(JOB/'worker/executed-plan.json') == read(JOB/'worker/application/executed-plan.json') == gpu_plan
        and runtime['worker_sha256'] == sha(worker.__file__) and runtime['plan_sha256'] == sha(ap)
        and runtime['UUID'] == worker.UUID and runtime['physical_GPU'] == 1 and runtime['capability'] == [12,0]
        and runtime['CPU_affinity'] == outer['CPU_affinity'] == launch['cores']
        and len(launch['cores']) == runtime['torch_threads'] == runtime['torch_interop_threads'] == 1
        and runtime['inherited_leases'] == outer['inherited_leases'] and len(set(outer['inherited_leases'])) == 2
        and all(n >= 3 for n in outer['inherited_leases']),'Actual child/source identity and preserved leases')
    require(runtime['worker_seconds'] <= 120 and outer['wall_seconds'] <= 120
        and runtime['peak_allocated_bytes'] <= runtime['peak_reserved_bytes'] <= 11*2**30
        and runtime['peak_RSS_bytes'] <= 16*2**30 and runtime['precision_flags_restored'] is True
        and runtime['precision_flags_false_during_arithmetic_source_guarded'] is True
        and runtime['compensated_launch_configuration'] == worker.base.CONFIG
        and runtime['new_GPU_F64_contractions'] == runtime['CPU_F64_contractions'] == runtime['F64_array_reads'] == 0,
        'Actual restored precision/resources/no reference work')
    inventory = runtime['owned_modules_before_arithmetic']
    require(inventory == runtime['owned_modules_at_exit'] == read(JOB/'worker/application/owned-module-inventory-before-arithmetic.json'),'Actual child owned source stable')
    for record in inventory.values():require(record['sha256'] == gpu_plan['source_sha256'][record['path']] == sha(record['path']),'Actual helper source pin')
    log = JOB/'worker/ncu-metrics.csv'
    require(log.stat().st_size <= 1024**2,'Bounded profiler failure log')
    text = log.read_text()
    errors = [line for line in text.splitlines() if line.startswith('==ERROR==')]
    require(len(errors) == 1 and 'ERR_NVGPUCTRPERM' in errors[0]
        and 'Metric Name' not in text and not (JOB/'worker/four-launch-profile.ncu-rep').exists(),
        'Original sole counter-permission error; no counter rows or profile report')
    version = read(JOB/'worker/ncu-version.json')
    require(version['exit_code'] == 0 and version['external_tool'] == gpu_plan['external_ncu'],'Actual profiler launcher/version provenance')
    artifact_bytes = 0
    for relative,link in outer['artifacts'].items():
        path = JOB/'worker'/relative
        require(link['path'] == str(path) and sha(path) == link['sha256'] and link['bytes'] == path.stat().st_size,'Retained original failure artifact')
        artifact_bytes += link['bytes']
    require(artifact_bytes <= 64*2**20,'Bounded retained failure artifacts')
    compiled = read(JOB/'worker/application/compiled-kernel-metadata.json')
    require(set(compiled) == {'old-batch-forward-AV','grouped-M8-forward-AV','old-batch-backward-QK-1','grouped-M1-backward-QK-1'},'Four actual child compiled handles')
    cases = worker.qualified_cases(gpu_plan)
    require(len(runtime['cases']) == 2,'Both actual child cases')
    for row,case in zip(runtime['cases'],cases):
        group = 8 if case['name'] == 'forward-AV' else 1
        require(row['name'] == case['name'] and row['original_capture'] == case['proof'] and row['actual_heads'] == list(range(8))
            and row['original_A_metadata'] == case['tensors']['A'] and row['original_B_metadata'] == case['tensors']['B']
            and row['selected_GROUP_M'] == group and row['original_inner_arithmetic_unchanged'] is True
            and row['numerical_recomputation'] is False and row['F64_array_reads'] == 0
            and [arm['arm'] for arm in row['profiled_arms']] == ['old_batch_control','grouped_M'+str(group)],'Actual qualified child arm provenance')
    require(worker.inverse(worker.source()) == worker.base.source(),'Original frozen profiling envelope inverse')
    hwm = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    require(hwm <= 300*2**20 and time.monotonic()-began <= 120 and all(n not in sys.modules for n in ('torch','numpy','triton')),'Bounded stream-only CPU failure audit')
    require(not output.exists(),'Fresh failure audit output')
    output.mkdir()
    original.write(output/'executed-plan.json',plan)
    result = dict(status='ACTUAL_COUNTER_PERMISSION_FAILURE_PRESERVED',GPU_receipt=receipt,first_profiler_error=errors[0],
        profiler_version=version,profile_log=dict(path=str(log),sha256=sha(log)),counter_rows=0,profile_report_available=False,
        actual_failed_job_source_archive_closure_verified=True,actual_inherited_leases_preserved=True,
        original_child_completed_and_precision_restored=True,actual_four_child_compiled_handles_retained=True,
        device_reported_L2_cache_bytes=runtime['device_reported_L2_cache_bytes'],A_bytes_per_actual_head=2*7437**2,
        cache_capacity_comparison_is_hypothesis_not_traffic_measurement=True,measured_DRAM_L2_SM_counters_available=False,
        prior_numerical_and_ordinary_timing_qualification_unchanged=True,new_F64_contractions=0,new_numerical_checks=False,
        no_permission_change_or_retry=True,full_training_or_hardware_ceiling_qualification=False,
        CPU_affinity=sorted(os.sched_getaffinity(0)),peak_RSS_bytes=hwm,wall_seconds=time.monotonic()-began)
    original.write(output/'readout-result.json',result)
    signal.setitimer(signal.ITIMER_REAL,0)
    print(json.dumps(dict(status=result['status'],peak_RSS_bytes=hwm,wall_seconds=result['wall_seconds'])))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',action='store_true')
    parser.add_argument('--plan',type=Path)
    parser.add_argument('--output',type=Path)
    args = parser.parse_args()
    if not args.run:print('{"dispatch_allowed":false,"framework_GPU_HTTP_calls":0}')
    else:
        original.require(args.plan and args.output,'Exact admitted CPU plan/fresh output required')
        assess(args.plan,args.output)
