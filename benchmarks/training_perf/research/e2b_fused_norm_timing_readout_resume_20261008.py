"""Default-off independent stdlib readout of the frozen two-board norm timing.

This admits one exact archived exclusive job and recomputes complete-call
event/wall statistics. It never promotes a kernel or a training configuration.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import statistics
import threading
import time

HERE = Path(__file__).resolve().parent
LABEL = 'e2b_fused_norm_timing_resume_20261008_exclusive_v3'
MANIFEST_SHA = '5d9b51bd372b2bdd49c4f0a8f4a917efca712b602828bafef6374d69ba8cd383'
PLAN_SHA = 'd8cff919751f628ec9a275af7117cbb4d61fa15863c7bb06b3c07ec3f1b3620d'
WORKER_SHA = '8399aa80b4ec4297338d05a3ffe38a42279bba4e9c2bb8ad38180f270b5b3b72'
KERNEL_SHA = '25e9293ec6aff871a1b831ebea2d226a42ab1878f7bfc83fe6e9776ac26daeb3'
CAPTURE_SHA = '5327689b086cb1a80323e717355a6693a2f2eaee793520ca431733bd7d77f796'
FIXTURE_SHA = 'bca842c5aa68eb3d2088340e40cf15af0f4c0a9206398961e321ab76c3ecf35f'
SCHEDULE = ('native', 'candidate', 'candidate', 'native')
CAPS = {'0':64, '1':4096, '2':4096, '3':64, '4':64, '5':64}


def require(value, reason):
    if not value:
        raise ValueError(reason)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def finite(value, positive=False):
    return type(value) in (int,float) and math.isfinite(value) and (value > 0 if positive else value >= 0)


def equivalent(actual, expected):
    if type(expected) in (float,int) and type(expected) is not bool:
        require(type(actual) in (float,int) and math.isfinite(actual)
                and math.isclose(actual,expected,rel_tol=1e-12,abs_tol=1e-12), 'Claimed raw summary differs')
    elif isinstance(expected,dict):
        require(isinstance(actual,dict) and actual.keys()==expected.keys(), 'Summary fields differ')
        for key,value in expected.items():
            equivalent(actual[key],value)
    else:
        require(actual==expected, 'Claimed summary differs')


def logical_contiguous(shape, strides):
    cursor=1
    for length,stride in zip(reversed(shape),reversed(strides)):
        if length != 1 and stride != cursor:
            return False
        cursor *= length
    return True


def raw_summary(blocks):
    require(len(blocks) in (4,12), 'Only declared first-cycle stop or all three cycles allowed')
    for index,block in enumerate(blocks):
        require(block['arm']==SCHEDULE[index%4] and block['cycle']==index//4
                and block['position']==index%4 and block['iterations']==128,
                'Actual ABBA cycle/position/iterations differ')
        require(finite(block['cuda_event_ms'],True) and finite(block['synchronized_wall_ms'],True),
                'Nonpositive or nonfinite complete timing block')
    arms={}
    for arm in ('native','candidate'):
        chosen=[block for block in blocks if block['arm']==arm]
        arms[arm]={}
        for metric in ('cuda_event_ms','synchronized_wall_ms'):
            values=[block[metric]/128 for block in chosen]
            arms[arm][metric]={'median_ms_per_complete_call':statistics.median(values),
                'min_ms_per_complete_call':min(values),'max_ms_per_complete_call':max(values)}
    return {'arms':arms,'native_over_candidate':{metric:
        arms['native'][metric]['median_ms_per_complete_call']/arms['candidate'][metric]['median_ms_per_complete_call']
        for metric in ('cuda_event_ms','synchronized_wall_ms')},'ABBA_cycles':len(blocks)//4,
        'complete_calls_per_arm':len(blocks)//2*128}


def clear_slow(first):
    return all(min(block[metric] for block in first if block['arm']=='candidate')
               >1.25*max(block[metric] for block in first if block['arm']=='native')
               for metric in ('cuda_event_ms','synchronized_wall_ms'))


def assess_case(value, expected):
    meta=expected['capture_metadata']
    require(value['kind']==expected['kind'] and value['module']==expected['module']
            and value['shape']==meta['shape'] and value['input_stride']==meta['stride']
            and value['incoming_stride']==meta['incoming_stride']
            and value['with_scale']==meta['with_scale'] and value['eps']==meta['eps'],
            'Actual case/module/BF16 layout/math differs')
    require(meta['dtype']=='torch.bfloat16' and meta['weight_requires_grad'] is False
            and meta['eps']==1e-6 and meta['shape'][-1] in (256,512,1536), 'Frozen math scope differs')
    packing=value['packing']
    xc=logical_contiguous(meta['shape'],meta['stride'])
    gc=logical_contiguous(meta['shape'],meta['incoming_stride'])
    require(packing=={'X_is_contiguous':xc,'gY_is_contiguous':gc,
        'X_contiguous_same_storage':xc,'gY_contiguous_same_storage':gc,
        'candidate_packing_in_every_complete_call':True}, 'Complete-call packing witness differs')
    summary=raw_summary(value['blocks'])
    slow=clear_slow(value['blocks'][:4])
    require(value['early_stopped_clearly_slower'] is (len(value['blocks'])==4)
            and slow==(len(value['blocks'])==4), 'Undeclared or missed strict earlystop')
    require(value['calls']=={arm:4+summary['complete_calls_per_arm'] for arm in SCHEDULE[:2]}
            and value['weight_gradients'] is False and value['optimizer_or_training_calls']==0,
            'Complete-call/warmup/gradient scope differs')
    require(finite(value['warmup_and_compile_seconds']) and finite(value['peak_allocator_bytes'],True)
            and value['peak_allocator_bytes']<=3.5*2**30, 'Case allocator/warmup cost invalid')
    equivalent(value['summary'],summary)
    return {**value,'independently_recomputed_summary':summary,
        'median_complete_cost_lower_in_both_measures':all(ratio>1 for ratio in summary['native_over_candidate'].values()),
        'candidate_median_time_change_percent':{metric:100*(1/ratio-1)
            for metric,ratio in summary['native_over_candidate'].items()},
        'all_candidate_blocks_faster_than_all_native_blocks':{metric:
            max(block[metric] for block in value['blocks'] if block['arm']=='candidate')
            <min(block[metric] for block in value['blocks'] if block['arm']=='native')
            for metric in ('cuda_event_ms','synchronized_wall_ms')}}


def snapshot(value, plan, pid):
    boards=value['training_boards'];owners=value['compute_processes']
    require(len(boards)==6 and {v['uuid'] for v in boards}==set(plan['uuids'])
            and {int(v['index']) for v in boards}==set(range(6)), 'Snapshot six reserved GPU identities differ')
    require(all(plan['uuids'][int(v['index'])]==v['uuid'] for v in boards)
            and all(v['pid']==pid and v['uuid'] in plan['uuids'] for v in owners),
            'Snapshot foreign process/physical device')
    return datetime.fromisoformat(value['utc'])


def archived(path, job, name):
    digest=job['source_sha256'][name]
    file=path/'sources'/digest
    require(sha(file)==digest, 'Archived source/input bytes differ: '+name)
    return file


def admit(path, expected):
    job,launch,receipt=[read(path/name) for name in ('job.json','launch.json','receipt.json')]
    require(path.name==job['label']==receipt['label']==LABEL and sha(path/'job.json')==expected['manifest_sha256']
            ==launch['job_sha256'], 'Wrong archived timing manifest/label')
    require(receipt['reason']=='completed' and receipt['exit_code']==0 and receipt['timed_out'] is False
            and not receipt.get('resource_violation') and finite(receipt['wall_seconds'],True)
            and receipt['wall_seconds']<=120, 'Timing receipt incomplete or exceeds original cost cap')
    require(job['kind']=='performance' and job['diagnostic_timing'] is False and job['dispatch_admitted'] is True
            and job['automatic_promotion'] is False and job['gpus']==launch['gpus']==receipt['gpus']==list(range(6))
            and job['cpu_threads']==2 and job['worker_threads']==1 and job['max_ram_gib']==4
            and job['timeout_seconds']==120 and job['max_gpu_memory_mib']==CAPS, 'Exclusive resource/protocol caps differ')
    require(len(launch['cores'])==len(set(launch['cores']))==2
            and launch['source_sha256']==job['source_sha256'], 'Launch cores/source closure differs')
    command=job['command'];planpath=command[command.index('--plan')+1]
    require(command==[expected['python'],expected['worker'],'--plan',expected['GPU_plan'],
                     '--output','{output}','--run'], 'Exact original timing CLI changed')
    actual=[arg.replace('{output}',str(path/'worker')) for arg in command]
    require(launch['command']==receipt['command']==actual and receipt['decision']==launch['decision']==job['decision'],
            'Actual dispatch argv/decision differs')
    planfile=archived(path,job,planpath)
    require(sha(planfile)==expected['GPU_plan_sha256'], 'Unreviewed archived timing plan')
    plan=read(planfile)
    require(plan['schema']=='e2b_fused_norm_timing_preparation_v2' and plan['dispatch_admitted'] is True
            and plan['automatic_promotion'] is False and plan['reserved_physical_GPUs']==list(range(6))
            and plan['execution_order']==[2,1] and plan['CPU_affinity_mode']=='inherit_queue_exact_two'
            and plan['iterations_per_block']==128 and plan['warmups_per_arm']==4 and plan['ABBA_cycles']==3
            and plan['ABBA_schedule']==list(SCHEDULE) and plan['max_allocator_GiB']==3.5,
            'Frozen admitted timing plan differs')
    require(job['source_sha256']=={**plan['source_sha256'],planpath:expected['GPU_plan_sha256']}
            and job['source_sha256'][expected['worker']]==expected['worker_sha256']
            and job['source_sha256'][plan['kernel']]==expected['kernel_sha256']
            and job['source_sha256'][plan['fixture']]==expected['fixture_sha256'], 'Original source/fixture closure differs')
    for name in job['source_sha256']:
        archived(path,job,name)
    require(launch['uuids']==plan['uuids'] and len(set(plan['uuids']))==6
            and launch['environment']['CUDA_VISIBLE_DEVICES'].split(',')==plan['uuids']
            and launch['environment']['CUDA_DEVICE_ORDER']=='PCI_BUS_ID'
            and all(launch['environment'][key]=='1' for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')),
            'Actual UUID/environment scope differs')
    require(plan['device_capabilities']=={'2':[8,9],'1':[12,0]} and len(plan['cases'])==4
            and [v['kind'] for v in plan['cases']]==['hidden','local_query','global_query','local_value'],
            'Four case/architecture coverage differs')
    for physical in (2,1):
        gate=plan['accuracy_admissions'][str(physical)]
        require(job['source_sha256'][gate['path']]==gate['sha256'], 'Independent accuracy evidence missing from archive')
        accuracy=read(archived(path,job,gate['path']))
        require(accuracy['schema']=='e2b_norm_fp64_accuracy_readout_v1' and accuracy['status']=='SCOPED_NUMERICAL_PASS'
                and all(accuracy[key] is True for key in ('both_arms_all_initial_and_supplementary_gates_pass',
                    'eligible_for_component_timing','native_qualified','candidate_qualified'))
                and accuracy['GPU_physical_id']==physical and accuracy['GPU_UUID']==plan['uuids'][physical]
                and accuracy['GPU_capability']==plan['device_capabilities'][str(physical)]
                and accuracy['candidate_kernel_sha256']==expected['kernel_sha256']
                and accuracy['capture_admission_sha256']==expected['capture_sha256']
                and accuracy['fixture_sha256']==expected['fixture_sha256']
                and accuracy['policy_sha256']==plan['accuracy_policy_sha256']
                and accuracy['evidence_sha256'][plan['accuracy_reader']]==plan['accuracy_reader_sha256'],
                'Independent architecture numerical prerequisite differs')
    return job,launch,receipt,plan


def analyze(path, expected):
    job,launch,receipt,plan=admit(path,expected)
    worker=path/'worker'
    result=read(worker/'norm-timing.json');runtime=read(worker/'norm-timing-runtime.json')
    require(result['schema']=='e2b_fused_norm_complete_timing_v2'
            and result['status']=='CONTROLLED_OPERATION_TIMING_COMPLETED'
            and result['automatic_promotion'] is False and result['training_calls']==0
            and result['plan_sha256']==expected['GPU_plan_sha256']
            and result['kernel_sha256']==expected['kernel_sha256']
            and result['capture_admission_sha256']==expected['capture_sha256']
            and result['fixture_sha256']==expected['fixture_sha256']
            and result['reserved_physical_GPUs']==list(range(6)) and result['execution_order']==[2,1],
            'Actual timing result scope/source differs')
    require(runtime['schema']=='e2b_fused_norm_timing_runtime_v2' and runtime['status']=='COMPLETED'
            and runtime['automatic_promotion'] is False and runtime['devices']==result['devices']
            and runtime['snapshot_before']==result['snapshot_before']
            and runtime['kernel_sha256']==result['kernel_sha256'] and runtime['fixture_sha256']==result['fixture_sha256'],
            'Completed passive runtime/result binding differs')
    cpu=result['CPU_resources']
    require(cpu['affinity']==launch['cores'] and cpu['max_threads']==2 and cpu['RAM_cap_GiB']==4
            and cpu['worker_timeout_seconds']==112 and finite(cpu['wall_seconds'],True)
            and cpu['wall_seconds']<=112 and cpu['wall_seconds']<=receipt['wall_seconds']
            and finite(cpu['peak_RSS_bytes'],True) and cpu['peak_RSS_bytes']<=4*2**30,
            'Actual worker CPU/RAM/lifetime caps differ')
    protocol=result['timing_protocol']
    require(protocol['ABBA_schedule']==list(SCHEDULE) and protocol['iterations_per_block']==128
            and protocol['planned_ABBA_cycles']==3 and protocol['warmups_per_arm']==4, 'Actual block protocol differs')
    require(set(result['accuracy_prerequisite'])=={'2','1'}, 'Actual two architecture prerequisites missing')
    times=[snapshot(result['snapshot_before'],plan,launch['pid'])]
    require(len(result['devices'])==2, 'Missing or extra timing device')
    devices=[]
    for value,physical in zip(result['devices'],(2,1)):
        require(value['physical_GPU']==physical and value['UUID']==plan['uuids'][physical]
                and value['capability']==plan['device_capabilities'][str(physical)] and len(value['cases'])==4,
                'Sequential physical architecture/case scope differs')
        prerequisite=result['accuracy_prerequisite'][str(physical)]
        require(prerequisite['path']==plan['accuracy_admissions'][str(physical)]['path']
                and prerequisite['sha256']==plan['accuracy_admissions'][str(physical)]['sha256']
                and prerequisite['physical_GPU']==physical and prerequisite['GPU_UUID']==value['UUID']
                and prerequisite['GPU_capability']==value['capability'], 'Runtime accuracy identity differs')
        times.append(snapshot(value['snapshot_before'],plan,launch['pid']))
        cases=[assess_case(actual,want) for actual,want in zip(value['cases'],plan['cases'])]
        times.append(snapshot(value['snapshot_after'],plan,launch['pid']))
        devices.append({**value,'cases':cases})
    times.append(snapshot(result['snapshot_after'],plan,launch['pid']))
    require(times==sorted(times) and datetime.fromisoformat(launch['started_utc'])<=times[0]
            and times[-1]<=datetime.fromisoformat(receipt['finished_utc']), 'Snapshot order outside dispatched lifetime')
    artifacts=result['JIT_artifacts'];cache=worker/'triton-cache'
    actualfiles={str(file.relative_to(worker)):file for file in cache.rglob('*') if file.is_file()}
    require(artifacts and set(artifacts)==set(actualfiles), 'Missing/extra fresh JIT artifact evidence')
    for name,value in artifacts.items():
        file=actualfiles[name]
        require(not file.is_symlink() and file.resolve().is_relative_to(cache.resolve())
                and file.stat().st_size==value['bytes'] and sha(file)==value['sha256'], 'JIT artifact bytes/path changed')
    require(any(name.endswith('.cubin') for name in artifacts), 'No compiled CUDA artifact retained')
    return {'schema':'e2b_fused_norm_timing_independent_readout_v1','status':'CONTROLLED_COMPONENT_TIMING_ADMITTED',
        'created_utc':datetime.now(timezone.utc).isoformat(),'job':str(path),'GPU_job_receipt':receipt,
        'source_sha256':job['source_sha256'],'manifest_sha256':sha(path/'job.json'),'GPU_plan_sha256':sha(path/'sources'/expected['GPU_plan_sha256']),
        'result_sha256':sha(worker/'norm-timing.json'),'runtime_sha256':sha(worker/'norm-timing-runtime.json'),
        'CPU_worker_resources':cpu,'accuracy_prerequisites':result['accuracy_prerequisite'],
        'devices':devices,'JIT_artifacts':artifacts,'all_raw_event_and_wall_summaries_recomputed':True,
        'automatic_promotion':False,'training_quality_qualified':False,'whole_input_numerical_bound':False,
        'hardware_limit_proven':False,'training_speedup_inferred':False,
        'limits':['Four retained standalone forward+localVJP cases, one controlled exclusive ABBA experiment per architecture.',
            'Candidate packing/allocation/statistics and native autograd included; compilation/setup/warmup excluded from steady blocks but retained and bounded by receipt.',
            'No training iteration scaling or energy-to-quality inference; cases are not weighted by observed full-training invocation frequency.',
            'Prior compact strict failure, original44 quality inconclusive and profile coverage/cost failures remain unchanged.']}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path);parser.add_argument('--output',type=Path)
    parser.add_argument('--run',action='store_true');args=parser.parse_args()
    if not args.run:
        print(json.dumps({'status':'prepared_only','GPU_calls':0,'actual_timing_read':False}));return
    require(args.plan and args.output,'Require admitted CPU plan and output')
    plan=read(args.plan)
    require(plan['schema']=='e2b_fused_norm_timing_readout_preparation_v1' and plan['dispatch_admitted'] is True,
            'Readout has no parent CPU admission')
    expected=plan['expected']
    require(expected['manifest_sha256']==MANIFEST_SHA and expected['GPU_plan_sha256']==PLAN_SHA
            and expected['worker_sha256']==WORKER_SHA and expected['kernel_sha256']==KERNEL_SHA
            and expected['capture_sha256']==CAPTURE_SHA and expected['fixture_sha256']==FIXTURE_SHA
            and Path(plan['job']).name==LABEL, 'CPU recipe changed frozen GPU evidence identity')
    require(len(os.sched_getaffinity(0))==2,'Require exactly two inherited CPU cores')
    began,stop=time.monotonic(),threading.Event()
    def guard():
        while not stop.wait(.1):
            if time.monotonic()-began>110 or resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024>2*2**30:
                os._exit(86)
    watcher=threading.Thread(target=guard,daemon=True);watcher.start()
    try:
        for name,digest in plan['source_sha256'].items():
            require(sha(name)==digest,'CPU reader source/prespec changed')
        report=analyze(Path(plan['job']),expected)
        report['CPU_plan_sha256']=sha(args.plan);report['reader_sha256']=sha(__file__)
        report['CPU_readout_resources']={'affinity':sorted(os.sched_getaffinity(0)),'threads':2,
            'wall_seconds':time.monotonic()-began,'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
            'RAM_cap_GiB':2,'worker_timeout_seconds':110,'GPU_calls':0,'framework_imports':0}
        args.output.parent.mkdir(parents=True,exist_ok=True)
        with args.output.open('x') as stream:json.dump(report,stream,indent=2,allow_nan=False);stream.write('\n')
        print(json.dumps({'status':report['status'],'path':str(args.output),'sha256':sha(args.output),
            'CPU_resources':report['CPU_readout_resources']}))
    finally:
        stop.set();watcher.join(timeout=1)


if __name__=='__main__':
    main()
