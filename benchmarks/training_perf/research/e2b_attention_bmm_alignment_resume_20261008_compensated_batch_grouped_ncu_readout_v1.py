"""Default-off stdlib source/closure/counter audit of four profiled actual kernels."""
import argparse
import csv
import hashlib
import itertools
import math
import os
from pathlib import Path
import resource
import sys
import time

import e2b_attention_bmm_alignment_resume_20261008_compensated_batch_grouped_ncu_v1 as worker

original,HERE,ROOT = worker.original,worker.HERE,worker.ROOT
JOB = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/e2b_attention_bmm_alignment_actual_batch_grouped_ncu_resume_20261008_gpu1_v1'


def counters(path):
    records = {}
    original.require(Path(path).stat().st_size <= 64*2**20,'Bounded actual CSV')
    with Path(path).open(newline='') as stream:
        for line in stream:
            fields = next(csv.reader([line]))
            if {'ID','Kernel Name','Metric Name','Metric Unit','Metric Value'} <= set(fields):break
        else:raise ValueError('Actual long-format raw metric CSV header missing; retain original CSV')
        for row in csv.DictReader(itertools.chain([line],stream)):
            metric = row.get('Metric Name')
            if metric not in worker.METRICS:continue
            identity = int(row['ID'])
            record = records.setdefault(identity,dict(kernel_name=row['Kernel Name'],metrics={},grid=row.get('Grid Size'),block=row.get('Block Size')))
            original.require(record['kernel_name'] == row['Kernel Name'] and metric not in record['metrics'],'Unique actual kernel/counter row')
            value = float(row['Metric Value'].replace(',',''))
            original.require(math.isfinite(value) and value >= 0,'Finite supported actual counter')
            record['metrics'][metric] = dict(value=value,unit=row['Metric Unit'])
    original.require(len(records) == 4 and all(set(r['metrics']) == set(worker.METRICS) and 'contraction' in r['kernel_name'] for r in records.values()),
        'All seven counters for exactly four actual contraction launches')
    for record in records.values():
        original.require(record['metrics']['gpu__time_duration.sum']['value'] > 0
            and 0 <= record['metrics']['lts__t_sector_hit_rate.pct']['value'] <= 100,'Positive profile time and bounded cache hit percentage')
    return [dict(profile_ID=identity,**records[identity]) for identity in sorted(records)]


def assess(output):
    began = time.monotonic()
    require,read,sha = original.require,original.read,original.sha
    require(len(os.sched_getaffinity(0)) == 1 and os.environ.get('CUDA_VISIBLE_DEVICES') == ''
        and all(os.environ.get(k) == '1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')),'One CPU/math1/emptyCUDA')
    ap,mf = [HERE/(worker.PREFIX+s) for s in ('admitted-plan-v1.json','manifest-v1.json')]
    plan,manifest = read(ap),read(mf)
    receipt,launch = read(JOB/'receipt.json'),read(JOB/'launch.json')
    require(receipt['exit_code'] == 0 and receipt['reason'] == 'completed' and not receipt['timed_out']
        and not receipt.get('resource_violation') and 0 < receipt['wall_seconds'] <= 150,'Successful actual profiler queue closure first')
    worker.plan_contract(read(worker.PREP),plan)
    command = [str(ROOT/'benchmarks/.venv/bin/python'),str(Path(worker.__file__)),'--run','--plan',str(ap),'--output',str(JOB/'worker')]
    require(receipt['command'] == launch['command'] == command and manifest['command'] == command[:-1]+['{output}']
        and manifest['gpus'] == launch['gpus'] == receipt['gpus'] == [1] and launch['uuids'] == [worker.UUID]
        and launch['environment']['CUDA_VISIBLE_DEVICES'] == worker.UUID,'Exact profiling G1 invocation')
    require(read(JOB/'job.json') == manifest and read(JOB/'worker/executed-plan.json') == plan
        and launch['job_sha256'] == sha(mf) and launch['source_sha256'] == manifest['source_sha256']
        and manifest['source_sha256'] == {**plan['source_sha256'],str(ap):sha(ap)}
        and manifest['cpu_threads'] == manifest['worker_threads'] == 1 and manifest['max_ram_gib'] == 16
        and manifest['max_gpu_memory_mib'] == {'1':12288} and manifest['timeout_seconds'] == 150
        and manifest['kind'] == 'diagnostic' and manifest['diagnostic_timing'] is True and manifest['environment'] == {},'Exact source/resource closure')
    for path,digest in manifest['source_sha256'].items():require(sha(path) == digest,'Frozen actual profiler source/input')
    for digest in set(manifest['source_sha256'].values()):require(sha(JOB/'sources'/digest) == digest,'Archived declared profiler source/input')
    require(worker.inverse(worker.source()) == worker.base.source()
        and hashlib.sha256(worker.source().encode()).hexdigest() == plan['source_fork_sha256'],'Original operation envelope inverse')
    outer = read(JOB/'worker/profile-worker-receipt.json')
    require(outer['completed'] is True and outer['error'] is None and outer['exit_code'] == 0 and outer['wall_seconds'] <= 120
        and outer['CPU_affinity'] == launch['cores'] and outer['UUID'] == worker.UUID
        and outer['metrics'] == list(worker.METRICS) and outer['profiled_launch_cap'] == 4
        and outer['cache_control'] == 'all' and outer['clock_control'] == 'none' and outer['replay_mode'] == 'kernel'
        and outer['new_F64_contractions'] == outer['F64_array_reads'] == 0 and outer['new_numerical_checks'] is False
        and outer['cold_cache_profile_diagnostic'] is True,'Actual bounded four-launch profiler receipt')
    artifact_bytes = 0
    for relative,link in outer['artifacts'].items():
        path = JOB/'worker'/relative
        require(link['path'] == str(path) and path.is_relative_to(JOB/'worker') and sha(path) == link['sha256']
            and link['bytes'] == path.stat().st_size,'Independent actual profiler artifact hash/bytes')
        artifact_bytes += link['bytes']
    require(artifact_bytes <= 64*2**20,'Retained profile cost cap')
    version = read(JOB/'worker/ncu-version.json')
    require(version['exit_code'] == 0 and version['external_tool'] == plan['external_ncu'] and version['stdout'],
        'Actual profiler version and explicit vendor archive limitation')
    app = JOB/'worker/application'
    runtime = read(app/'operation-result.json')
    require(runtime['completed'] is True and runtime['error'] is None and runtime['schema'] == 'e2b_attention_grouped_four_launch_profile_v1'
        and runtime['worker_sha256'] == sha(worker.__file__) and runtime['plan_sha256'] == sha(ap)
        and runtime['UUID'] == worker.UUID and runtime['capability'] == [12,0] and runtime['physical_GPU'] == 1
        and runtime['CPU_affinity'] == launch['cores'] and runtime['torch_threads'] == runtime['torch_interop_threads'] == 1
        and runtime['worker_seconds'] <= 120 and runtime['peak_allocated_bytes'] <= runtime['peak_reserved_bytes'] <= 11*2**30
        and runtime['peak_RSS_bytes'] <= 16*2**30 and runtime['precision_flags_restored'] is True
        and runtime['precision_flags_false_during_arithmetic_source_guarded'] is True
        and runtime['new_GPU_F64_contractions'] == runtime['CPU_F64_contractions'] == runtime['F64_array_reads'] == 0,'Actual child flags/caps/no reference work')
    inventory = runtime['owned_modules_before_arithmetic']
    require(inventory == runtime['owned_modules_at_exit'] == read(app/'owned-module-inventory-before-arithmetic.json'),'Actual child owned modules stable')
    for entry in inventory.values():require(entry['sha256'] == plan['source_sha256'][entry['path']] == sha(entry['path']),'Actual owned module source pin')
    cases = worker.qualified_cases(plan)
    require(len(runtime['cases']) == 2,'Both actual profiling cases')
    association = []
    for row,case in zip(runtime['cases'],cases):
        group = 8 if case['name'] == 'forward-AV' else 1
        require(row['name'] == case['name'] and row['original_capture'] == case['proof'] and row['actual_heads'] == list(range(8))
            and row['original_A_metadata'] == case['tensors']['A'] and row['original_B_metadata'] == case['tensors']['B']
            and row['selected_GROUP_M'] == group and row['original_inner_arithmetic_unchanged'] is True
            and row['numerical_recomputation'] is False and row['F64_array_reads'] == 0
            and [r['arm'] for r in row['profiled_arms']] == ['old_batch_control','grouped_M'+str(group)],'Exact actual four-arm identity/order')
        for arm in row['profiled_arms']:
            require(arm['shape'] == [8,7437,512] and arm['stride'] == [7437*512,512,1]
                and arm['dtype'] == 'torch.bfloat16' and arm['complete_output_allocation_inside_profile_range'] is True,'Complete actual8 output allocation')
            association.append(dict(name=case['name'],arm=arm['arm']))
    collected = [dict(**arm,**metric) for arm,metric in zip(association,counters(JOB/'worker/ncu-metrics.csv'))]
    compiled = read(app/'compiled-kernel-metadata.json')
    require(set(compiled) == {'old-batch-forward-AV','grouped-M8-forward-AV','old-batch-backward-QK-1','grouped-M1-backward-QK-1'},'Exactly four actual compiled kernel handles')
    compiled_bytes = 0
    for name,record in compiled.items():
        source = Path(worker.base.prior.kernels.__file__) if name.startswith('old-batch-') else Path(worker.base.kernels.__file__)
        require(record['source_path'] == str(source) and record['source_sha256'] == plan['source_sha256'][str(source)]
            and record['target_arch'] == 120 and record['num_warps'] == 4 and record['n_regs'] >= 0 and record['n_spills'] >= 0
            and record['shared_bytes'] >= 0 and set(record['artifacts']) == {'ptx','cubin'},'Actual compiled source/resources')
        for kind,link in record['artifacts'].items():
            path = Path(link['path'])
            require(path.parent == app and path.suffix == '.'+kind and link['sha256'] == sha(path) and link['bytes'] == path.stat().st_size > 0,'Actual compiled PTX/cubin binding')
            compiled_bytes += link['bytes']
    hwm = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    require(compiled_bytes <= 16*2**20 and hwm <= 300*2**20 and time.monotonic()-began <= 120
        and all(n not in sys.modules for n in ('torch','numpy','triton')),'Bounded stream-only CPU counter audit')
    result = dict(status='ACTUAL_FOUR_LAUNCH_NCU_SOURCE_COUNTER_AUDIT_PASS',GPU_receipt=receipt,profiler_version=version,
        counters=collected,device_reported_L2_cache_bytes=runtime['device_reported_L2_cache_bytes'],compiled_kernel_metadata=compiled,
        compiled_binary_bytes=compiled_bytes,profile_artifact_bytes=artifact_bytes,source_and_archived_inputs_verified=True,
        actual_profiled_arm_association_source_verified=True,cold_cache_counter_diagnostic=True,
        multipass_counter_replay_distinct_from_ordinary_warm_timing=True,external_vendor_injected_libraries_not_archived=True,
        new_F64_contractions=0,F64_array_reads=0,new_numerical_checks=False,full_SFT_or_training_quality_qualification=False,
        CPU_affinity=sorted(os.sched_getaffinity(0)),peak_RSS_bytes=hwm,wall_seconds=time.monotonic()-began)
    original.write(output,result)
    print(original.json.dumps(dict(status=result['status'],wall_seconds=result['wall_seconds'],peak_RSS_bytes=hwm)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',action='store_true')
    parser.add_argument('--output',type=Path)
    args = parser.parse_args()
    if not args.run:print('{"dispatch_allowed":false,"framework_GPU_HTTP_calls":0}')
    else:
        original.require(args.output,'Fresh explicit CPU result required')
        assess(args.output)
