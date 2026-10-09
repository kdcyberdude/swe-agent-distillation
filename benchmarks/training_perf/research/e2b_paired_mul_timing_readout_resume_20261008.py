"""Default-off stdlib admission and raw-block readout of one paired-Mul timing.

Only the captured narrow BF16 complete API is covered. A performance pass can
permit a short exact training regression; it is never training qualification.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import resource
import statistics
import threading
import time

from e2b_fused_norm_timing_readout_resume_20261008 import (
    require, read, sha, finite, equivalent, logical_contiguous, raw_summary,
    clear_slow, snapshot, archived, SCHEDULE)
from e2b_paired_mul_ptx_semantics_resume_20261008 import compiled_semantics
from e2b_paired_mul_operation_resume_20261008 import checked_metadata

HERE=Path(__file__).resolve().parent
LABEL='e2b_paired_mul_timing_resume_20261008_exclusive_v2'
MANIFEST_SHA='e525df69d5733bdd2c2276a9194453b4e0c47fcd64e56d1ef6fbe93f3aeffc9f'
PLAN_SHA='31ca7355d5b2fcb67337b4041446fabf245fd5ea77c6730455b4c7c21e745d5e'
WORKER_SHA='9b89b68c31823a0f163dd1dd15e6a95b6b565e9b931b77fb9b9f2290eeb83064'
KERNEL_SHA='c3560f254a573116a659201f7cde60805ff53f0f75eeee887392412b616257bc'
CAPTURE_SHA='9f5fd8e6b09130d0a67eb7dc14cd76768d216b1bf0334eade52d13fb5fa1944a'
FIXTURE_SHA='22fb1b2c5816ba0e9c47c86ce8a70ee84eb19c1db317e1aa1bbb7659a31defbc'
ACCURACY_SHA='0b413f3b2100d778f83791db7b6ba4d25631c5d34c5339530fbe70e8f17f819a'
SHAPE=[1,7892,6144]
CAPS={'0':64,'1':2048,'2':2048,'3':64,'4':64,'5':64}
RESOURCES={'cpu_threads':2,'worker_threads':1,'max_ram_gib':4,'timeout_seconds':180,
    'worker_timeout_seconds':170,'per_device_wall_seconds':90,'max_gpu_memory_mib':CAPS}


def assess_device(value,plan,physical):
    require(value['physical_GPU']==physical and value['UUID']==plan['uuids'][physical]
            and value['actual_CUDA_UUID'].removeprefix('GPU-').lower()==value['UUID'].removeprefix('GPU-').lower()
            and value['capability']==plan['device_capabilities'][str(physical)]
            and value['shape']==SHAPE and value['elements_per_output']==48488448,
            'Physical architecture, captured shape or output coverage differs')
    metadata=plan['case']['original_tensor_metadata'];packing={}
    for name in ('A','U','gZ'):
        stride=metadata[name]['stride'];contiguous=logical_contiguous(SHAPE,stride)
        packing[name]={'original_stride':stride,'packed_stride':[48488448,6144,1],
            'materialized':not contiguous,'packing_in_every_candidate_call':True}
    require(value['packing']==packing,'Original layout or per-call packing witness differs')
    summary=raw_summary(value['blocks']);stopped=len(value['blocks'])==4
    require(value['early_stopped_clearly_slower'] is stopped
            and clear_slow(value['blocks'][:4]) is stopped,'Undeclared or missed strict earlystop')
    require(value['calls']=={arm:4+summary['complete_calls_per_arm'] for arm in ('native','candidate')}
            and value['autograd_calls']==value['optimizer_or_training_calls']==0
            and value['complete_outputs_per_call']==2,'Fresh tuple API/warmup/count scope differs')
    require(finite(value['warmup_and_compile_seconds']) and finite(value['peak_allocator_bytes'],True)
            and value['peak_allocator_bytes']<=1.5*2**30 and finite(value['device_wall_seconds'],True)
            and value['device_wall_seconds']<=90
            and sum(block['synchronized_wall_ms'] for block in value['blocks'])/1000
                +value['warmup_and_compile_seconds']<=value['device_wall_seconds']+1e-6,
            'Per-device lifetime/allocator/complete measured cost invalid')
    equivalent(value['summary'],summary)
    cycles=[]
    for offset in range(0,len(value['blocks']),4):
        chosen=value['blocks'][offset:offset+4]
        cycles.append({metric:statistics.median(block[metric] for block in chosen if block['arm']=='native')
            /statistics.median(block[metric] for block in chosen if block['arm']=='candidate')
            for metric in ('cuda_event_ms','synchronized_wall_ms')})
    gain=(not stopped and all(ratio>1 for ratio in summary['native_over_candidate'].values())
          and all(ratio>1 for cycle in cycles for ratio in cycle.values()))
    return {**value,'independently_recomputed_summary':summary,'per_cycle_native_over_candidate':cycles,
        'complete_API_gain_gate_pass':gain,'candidate_median_time_change_percent':{
            metric:100*(1/ratio-1) for metric,ratio in summary['native_over_candidate'].items()}}


def admit(path,expected):
    job,launch,receipt=[read(path/name) for name in ('job.json','launch.json','receipt.json')]
    require(path.name==job['label']==receipt['label']==LABEL
            and sha(path/'job.json')==expected['manifest_sha256']==launch['job_sha256'],
            'Wrong archived timing manifest/label')
    require(receipt['reason']=='completed' and receipt['exit_code']==0 and receipt['timed_out'] is False
            and not receipt.get('resource_violation') and finite(receipt['wall_seconds'],True)
            and receipt['wall_seconds']<=180,'Incomplete or over-budget original timing receipt')
    require(job['kind']=='performance' and job['diagnostic_timing'] is False and job['dispatch_allowed'] is True
            and job['automatic_promotion'] is False and job['gpus']==launch['gpus']==receipt['gpus']==list(range(6))
            and all(job[key]==value for key,value in RESOURCES.items())
            and len(launch['cores'])==len(set(launch['cores']))==2
            and launch['source_sha256']==job['source_sha256'],'Exclusive resource/source closure differs')
    command=[expected['python'],expected['worker'],'--run','--plan',expected['GPU_plan'],'--output','{output}']
    actual=[arg.replace('{output}',str(path/'worker')) for arg in command]
    require(job['command']==command and launch['command']==receipt['command']==actual
            and receipt['decision']==launch['decision']==job['decision'],'Actual original argv/decision differs')
    planfile=archived(path,job,expected['GPU_plan'])
    require(sha(planfile)==expected['GPU_plan_sha256'],'Unreviewed archived timing plan')
    plan=read(planfile)
    require(plan['schema']=='e2b_paired_mul_timing_preparation_v1' and plan['dispatch_admitted'] is True
            and plan['automatic_promotion'] is False and plan['reserved_physical_GPUs']==list(range(6))
            and plan['execution_order']==[2,1] and plan['CPU_affinity_mode']=='inherit_queue_exact_two'
            and plan['resources']==RESOURCES and plan['max_allocator_GiB']==1.5
            and plan['iterations_per_block']==128 and plan['warmups_per_arm']==4 and plan['ABBA_cycles']==3
            and plan['ABBA_schedule']==list(SCHEDULE),'Frozen admitted protocol differs')
    require(job['source_sha256']=={**plan['source_sha256'],expected['GPU_plan']:expected['GPU_plan_sha256']}
            and job['source_sha256'][expected['worker']]==expected['worker_sha256']
            and job['source_sha256'][plan['kernel']]==expected['kernel_sha256'],
            'Original worker/kernel/source closure differs')
    for name in job['source_sha256']:archived(path,job,name)
    require(launch['uuids']==plan['uuids'] and len(set(plan['uuids']))==6
            and launch['environment']['CUDA_VISIBLE_DEVICES'].split(',')==plan['uuids']
            and launch['environment']['CUDA_DEVICE_ORDER']=='PCI_BUS_ID'
            and all(launch['environment'][key]=='1' for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'))
            and plan['device_capabilities']=={'2':[8,9],'1':[12,0]},'Actual architecture/environment differs')
    capture_binding=plan['capture_admission'];accuracy_binding=plan['accuracy_admission']
    require(capture_binding['sha256']==expected['capture_sha256'] and accuracy_binding['sha256']==expected['accuracy_sha256']
            and plan['fixture']['sha256']==expected['fixture_sha256'],'Input/accuracy evidence identity differs')
    capture=read(archived(path,job,capture_binding['path']));accuracy=read(archived(path,job,accuracy_binding['path']))
    require(job['source_sha256'][capture_binding['path']]==capture_binding['sha256']
            and job['source_sha256'][accuracy_binding['path']]==accuracy_binding['sha256']
            and capture['schema']=='e2b_native_mlp_mul_capture_readout_v1'
            and capture['status']=='NATIVE_MLP_MUL_FIXTURES_SOURCE_AND_TRAJECTORY_ADMITTED'
            and capture['eligible_for_paired_mul_operation'] is True and capture['candidate_arithmetic_qualified'] is False
            and capture['automatic_promotion'] is False and capture['case']==plan['case']
            and plan['fixture']=={'path':capture['fixture']['path'],'sha256':expected['fixture_sha256'],
                                 'header_sha256':capture['fixture']['header_sha256']},'Captured primitive/source admission differs')
    checked_metadata(capture['case'],capture['fixture']['tensors'])
    require(accuracy['schema']=='e2b_paired_mul_operation_readout_v2'
            and accuracy['status']=='FULL_BF16_BYTES_EXACT_OPERATION_ADMITTED'
            and all(accuracy[key] is True for key in ('both_architectures_all_required_gates_pass',
                'eligible_for_component_timing','native_qualified','candidate_qualified'))
            and accuracy['candidate_kernel_sha256']==expected['kernel_sha256']
            and accuracy['capture_admission_sha256']==expected['capture_sha256']
            and accuracy['fixture_sha256']==expected['fixture_sha256']
            and accuracy['original_FP32_compiled_gate']=='FAIL_RETAINED'
            and accuracy['evidence_sha256'][plan['accuracy_reader']]==plan['accuracy_reader_sha256']
            and set(accuracy['devices'])=={'2','1'},'Independent numerical prerequisite differs')
    for physical in (2,1):
        value=accuracy['devices'][str(physical)]
        require(value['physical_GPU']==physical and value['GPU_UUID']==plan['uuids'][physical]
                and value['GPU_capability']==plan['device_capabilities'][str(physical)]
                and all(value[key] is True for key in ('native_qualified','candidate_qualified','eligible_for_component_timing'))
                and len(value['full_comparisons'])==6 and all(flag is True for flag in value['full_comparisons'].values())
                and len(value['finite'])==4 and all(flag is True for flag in value['finite'].values()),
                'Architecture lacks full original/native/candidate byte prerequisite')
    return job,launch,receipt,plan


def jit_artifacts(worker,claims):
    cache=worker/'triton-cache';files={str(file.relative_to(worker)):file for file in cache.rglob('*') if file.is_file()}
    require(claims and set(claims)==set(files),'Missing/extra fresh JIT evidence')
    for name,value in claims.items():
        file=files[name]
        require(not file.is_symlink() and file.resolve().is_relative_to(cache.resolve())
                and file.stat().st_size==value['bytes'] and sha(file)==value['sha256'],'JIT artifact bytes/path differ')
    ptx=[file for name,file in files.items() if name.endswith('.ptx')];semantics={}
    require(len(ptx)==2 and sum(name.endswith('.cubin') for name in files)==2,'Two architecture JIT binaries required')
    for file in ptx:
        text=file.read_text();physical=2 if '.target sm_89' in text else 1
        require(str(physical) not in semantics,'Duplicate/foreign compiled architecture')
        semantics[str(physical)]=compiled_semantics(text,physical)
    require(set(semantics)=={'2','1'},'Missing compiled SM89/SM120 primitive')
    return semantics


def analyze(path,expected):
    job,launch,receipt,plan=admit(path,expected);worker=path/'worker'
    result=read(worker/'paired-mul-timing.json');runtime=read(worker/'paired-mul-timing-runtime.json')
    require(result['schema']=='e2b_paired_mul_complete_timing_v1'
            and result['status']=='CONTROLLED_OPERATION_TIMING_COMPLETED'
            and result['automatic_promotion'] is False and result['training_calls']==0
            and result['plan_sha256']==expected['GPU_plan_sha256']
            and result['kernel_sha256']==expected['kernel_sha256']
            and result['capture_admission_sha256']==expected['capture_sha256']
            and result['fixture_sha256']==expected['fixture_sha256']
            and result['reserved_physical_GPUs']==list(range(6)) and result['execution_order']==[2,1]
            and result['Torch_version']==plan['torch_version'] and result['Torch_commit']==plan['torch_commit']
            and result['Torch_threads']==result['Torch_interop_threads']==1 and result['Triton_version']==plan['triton_version']
            and result['original_FP32_compiled_gate']=='FAIL_RETAINED','Result math/runtime/source scope differs')
    require(runtime['schema']=='e2b_paired_mul_timing_runtime_v1' and runtime['status']=='COMPLETED'
            and runtime['automatic_promotion'] is False and runtime['devices']==result['devices']
            and runtime['snapshot_before']==result['snapshot_before']
            and runtime['kernel_sha256']==result['kernel_sha256'] and runtime['fixture_sha256']==result['fixture_sha256'],
            'Passive completed runtime/result differs')
    cpu=result['CPU_resources']
    require(cpu['affinity']==launch['cores'] and cpu['max_threads']==2 and cpu['RAM_cap_GiB']==4
            and cpu['worker_timeout_seconds']==170 and cpu['per_device_timeout_seconds']==90
            and finite(cpu['wall_seconds'],True) and cpu['wall_seconds']<=170
            and cpu['wall_seconds']<=receipt['wall_seconds'] and finite(cpu['peak_RSS_bytes'],True)
            and cpu['peak_RSS_bytes']<=4*2**30,'Worker resource/lifetime differs')
    protocol=result['timing_protocol']
    require(protocol['ABBA_schedule']==list(SCHEDULE) and protocol['iterations_per_block']==128
            and protocol['planned_ABBA_cycles']==3 and protocol['warmups_per_arm']==4,'Actual ABBA differs')
    prerequisite=result['accuracy_prerequisite']
    require(prerequisite['path']==plan['accuracy_admission']['path']
            and prerequisite['sha256']==plan['accuracy_admission']['sha256'],'Runtime numerical binding differs')
    times=[snapshot(result['snapshot_before'],plan,launch['pid'])];devices=[]
    require(len(result['devices'])==2,'Missing or extra timing device')
    for value,physical in zip(result['devices'],(2,1)):
        times.append(snapshot(value['snapshot_before'],plan,launch['pid']))
        devices.append(assess_device(value,plan,physical))
        times.append(snapshot(value['snapshot_after'],plan,launch['pid']))
    times.append(snapshot(result['snapshot_after'],plan,launch['pid']))
    require(times==sorted(times) and datetime.fromisoformat(launch['started_utc'])<=times[0]
            and times[-1]<=datetime.fromisoformat(receipt['finished_utc'])
            and sum(value['device_wall_seconds'] for value in devices)<=cpu['wall_seconds']+1e-6,
            'Sequential exclusive snapshots/lifetime invalid')
    semantics=jit_artifacts(worker,result['JIT_artifacts'])
    eligible=all(value['complete_API_gain_gate_pass'] for value in devices)
    return {'schema':'e2b_paired_mul_timing_readout_v1','status':'CONTROLLED_COMPONENT_TIMING_ADMITTED',
        'created_utc':datetime.now(timezone.utc).isoformat(),'job':str(path),'GPU_job_receipt':receipt,
        'manifest_sha256':sha(path/'job.json'),'GPU_plan_sha256':expected['GPU_plan_sha256'],
        'worker_sha256':expected['worker_sha256'],'candidate_kernel_sha256':expected['kernel_sha256'],
        'capture_admission_sha256':expected['capture_sha256'],'fixture_sha256':expected['fixture_sha256'],
        'accuracy_admission':plan['accuracy_admission'],'source_sha256':job['source_sha256'],
        'result_sha256':sha(worker/'paired-mul-timing.json'),'runtime_sha256':sha(worker/'paired-mul-timing-runtime.json'),
        'CPU_worker_resources':cpu,'devices':devices,'JIT_artifacts':result['JIT_artifacts'],
        'independent_compiled_semantics':semantics,'all_raw_event_and_wall_summaries_recomputed':True,
        'both_architectures_complete_API_gain_gate_pass':eligible,'eligible_for_short_training_regression':eligible,
        'original_FP32_compiled_gate':'FAIL_RETAINED','automatic_promotion':False,'training_quality_qualified':False,
        'training_speedup_inferred':False,'hardware_limit_proven':False,
        'limits':['One retained narrow nativeNorm BF16 incoming; wide/currentfusedNorm incoming not covered.',
            'Fixed complete API includes fresh two outputs, Python calls and percall packing; setup/compile/warmup excluded from steady blocks but receipt bounded.',
            'Performance gate: no earlystop, three cycles, pooled and every cycle medians native/candidate >1 for BOTH event and wall on BOTH architectures.',
            'Primitive numerical admission reused, no new tolerance or universal native FTZ/SASS equivalence claim.',
            'No autograd integration, distributed training speed or quality claim; original compact strict/profile/original44 caveats unchanged.']}


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--plan',type=Path)
    parser.add_argument('--output',type=Path);parser.add_argument('--run',action='store_true');args=parser.parse_args()
    if not args.run:
        print(json.dumps({'status':'prepared_only','GPU_calls':0,'actual_timing_read':False}));return
    require(args.plan and args.output,'Declare admitted CPU plan and fresh report')
    plan=read(args.plan);require(plan['schema']=='e2b_paired_mul_timing_readout_preparation_v1'
        and plan['dispatch_admitted'] is True,'Readout has no parent admission')
    expected=plan['expected']
    require(expected['manifest_sha256']==MANIFEST_SHA and expected['GPU_plan_sha256']==PLAN_SHA
            and expected['worker_sha256']==WORKER_SHA and expected['kernel_sha256']==KERNEL_SHA
            and expected['capture_sha256']==CAPTURE_SHA and expected['fixture_sha256']==FIXTURE_SHA
            and expected['accuracy_sha256']==ACCURACY_SHA and Path(plan['job']).name==LABEL,
            'CPU recipe changed frozen GPU evidence')
    require(len(os.sched_getaffinity(0))==2,'Require exactly two inherited CPU cores')
    began,stop=time.monotonic(),threading.Event()
    def guard():
        while not stop.wait(.1):
            if time.monotonic()-began>110 or resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024>2*2**30:os._exit(86)
    watcher=threading.Thread(target=guard,daemon=True);watcher.start()
    try:
        for name,digest in plan['source_sha256'].items():require(sha(name)==digest,'CPU reader/prespec changed')
        report=analyze(Path(plan['job']),expected)
        report['CPU_plan_sha256']=sha(args.plan);report['reader_sha256']=sha(__file__)
        report['CPU_readout_resources']={'affinity':sorted(os.sched_getaffinity(0)),'threads':2,
            'wall_seconds':time.monotonic()-began,'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
            'RAM_cap_GiB':2,'worker_timeout_seconds':110,'GPU_calls':0,'framework_imports':0}
        args.output.parent.mkdir(parents=True,exist_ok=True)
        with args.output.open('x') as stream:json.dump(report,stream,indent=2,allow_nan=False);stream.write('\n')
        print(json.dumps({'status':report['status'],'path':str(args.output),'sha256':sha(args.output),
            'eligible_for_short_training_regression':report['eligible_for_short_training_regression'],
            'CPU_resources':report['CPU_readout_resources']}))
    finally:stop.set();watcher.join(timeout=1)


if __name__=='__main__':main()
