"""Default-off controlled complete RMSNorm forward/local-VJP timing.

All six training GPUs are reserved; only physical2 then physical1 execute.
An independently admitted accuracy result is mandatory. No training promotion.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import resource
import statistics
import subprocess
import sys
import threading
import time

HERE = Path(__file__).resolve().parent
KERNEL_SHA = '25e9293ec6aff871a1b831ebea2d226a42ab1878f7bfc83fe6e9776ac26daeb3'
CAPTURE_SHA = '5327689b086cb1a80323e717355a6693a2f2eaee793520ca431733bd7d77f796'
FIXTURE_SHA = 'bca842c5aa68eb3d2088340e40cf15af0f4c0a9206398961e321ab76c3ecf35f'
SCHEDULE = ('native', 'candidate', 'candidate', 'native')


def require(value, reason):
    if not value:
        raise ValueError(reason)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for data in iter(lambda: stream.read(1 << 20), b''):
            digest.update(data)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def contiguous(shape, strides):
    cursor = 1
    for length, stride in zip(reversed(shape), reversed(strides)):
        if length != 1 and stride != cursor:
            return False
        cursor *= length
    return True


def admit_metadata(plan, capture):
    require(capture['schema'] == 'e2b_actual_norm_capture_readout_v1'
            and capture['status'] == 'NATIVE_NORM_FIXTURES_SOURCE_AND_TRAJECTORY_ADMITTED'
            and capture['captured_rank'] == 2 and capture['captured_update'] == 1
            and capture['fixture']['file_sha256'] == FIXTURE_SHA
            and capture['candidate_qualified'] is False and capture['performance_evidence'] is False,
            'Admitted capture fixture identity/scope differs')
    require(len(capture['same_implementation_repeatability']) == 6
            and all(v['rank'] == rank and v['warmup_and_update1_exact'] is True
                    for rank,v in enumerate(capture['same_implementation_repeatability'])),
            'All-six capture repeatability missing')
    actual = {v['module']:v for v in capture['cases']}
    require(len(actual) == 4 and set(actual) == {v['module'] for v in plan['cases']}, 'Four exact norm cases required')
    for expected in plan['cases']:
        value = actual[expected['module']]
        require(value == expected['capture_metadata'] and value['shape'] == expected['shape']
                and value['shape'][0] == 1 and 0 < value['shape'][1] <= 8192
                and value['shape'][-1] in (256,512,1536) and value['eps'] == 1e-6
                and value['dtype'] == 'torch.bfloat16' and value['device'] == 'cuda:2'
                and value['weight_requires_grad'] is False and value['incoming_observations'] == 1,
                'Actual captured norm shape/math/layout differs')
        require(len(value['shape']) == len(value['stride']) == len(value['incoming_stride'])
                and all(type(n) is int and n > 0 for n in value['shape'])
                and all(type(n) is int and n >= 0 for n in value['stride']+value['incoming_stride']),
                'Unbounded or invalid norm stride')
        fields={'X','Y','gY'}|({'W'} if value['with_scale'] else set())
        require(set(value['tensors']) == {value['module']+'.'+key for key in fields}, 'Native tensor coverage differs')
        require(all(v['dtype'] == 'BF16' and v['finite'] is True for v in value['tensors'].values()),
                'Captured BF16/finite admission differs')
    return actual


def accuracy_gate(plan):
    gates = plan['accuracy_admissions']
    require(isinstance(gates,dict) and set(gates)=={'2','1'}, 'Both architecture accuracy admissions required')
    answers={}
    for physical in (2,1):
        gate=gates[str(physical)]
        require(isinstance(gate,dict) and gate['path'] and gate['sha256'], 'Missing independent architecture accuracy admission')
        require(sha(gate['path'])==gate['sha256'], 'Pinned independent architecture accuracy result differs')
        value=read(gate['path'])
        require(value['schema']=='e2b_norm_fp64_accuracy_readout_v1' and value['status']=='SCOPED_NUMERICAL_PASS'
                and value['both_arms_all_initial_and_supplementary_gates_pass'] is True
                and value['eligible_for_component_timing'] is True
                and value['native_qualified'] is True and value['candidate_qualified'] is True
                and value['candidate_kernel_sha256']==KERNEL_SHA
                and value['capture_admission_sha256']==CAPTURE_SHA and value['fixture_sha256']==FIXTURE_SHA
                and value['policy_sha256']==plan['accuracy_policy_sha256']
                and value['GPU_physical_id']==physical and value['GPU_UUID']==plan['uuids'][physical]
                and value['GPU_capability']==plan['device_capabilities'][str(physical)]
                and value['evidence_sha256'][plan['accuracy_reader']]==plan['accuracy_reader_sha256'],
                'Prospective operation accuracy has not qualified this architecture/input/kernel domain')
        answers[str(physical)]={'path':gate['path'],'sha256':gate['sha256'],'physical_GPU':physical,
            'GPU_capability':value['GPU_capability'],'GPU_UUID':value['GPU_UUID'],
            'scope':'Independent four-case initial/supplemental operation accuracy; no full-input or training qualification.'}
    return answers


def summarize(blocks, iterations):
    require(blocks and len(blocks)%4 == 0 and iterations == 128, 'Incomplete fixed ABBA blocks')
    require([v['arm'] for v in blocks] == list(SCHEDULE)*(len(blocks)//4), 'Changed ABBA order')
    require(all(v['iterations'] == iterations and all(math.isfinite(v[k]) and v[k] > 0
                for k in ('cuda_event_ms','synchronized_wall_ms')) for v in blocks), 'Invalid timing sample')
    arms={}
    for arm in ('native','candidate'):
        chosen=[v for v in blocks if v['arm'] == arm]
        arms[arm]={metric:{'median_ms_per_complete_call':statistics.median(v[metric]/iterations for v in chosen),
            'min_ms_per_complete_call':min(v[metric]/iterations for v in chosen),
            'max_ms_per_complete_call':max(v[metric]/iterations for v in chosen)}
            for metric in ('cuda_event_ms','synchronized_wall_ms')}
    return {'arms':arms,'native_over_candidate':{k:
        arms['native'][k]['median_ms_per_complete_call']/arms['candidate'][k]['median_ms_per_complete_call']
        for k in ('cuda_event_ms','synchronized_wall_ms')},'ABBA_cycles':len(blocks)//4,
        'complete_calls_per_arm':len(blocks)//2*iterations}


def clearly_slower(blocks):
    if len(blocks) != 4:
        return False
    require([v['arm'] for v in blocks] == list(SCHEDULE), 'Changed early-stop cohort')
    return all(min(v[key] for v in blocks if v['arm']=='candidate')
               > 1.25*max(v[key] for v in blocks if v['arm']=='native')
               for key in ('cuda_event_ms','synchronized_wall_ms'))


def snapshot(uuids):
    names=('index','uuid','name','temperature.gpu','power.draw','clocks.sm','clocks.mem',
           'utilization.gpu','memory.used','memory.total')
    output=subprocess.run(['nvidia-smi','--query-gpu='+','.join(names),
        '--format=csv,noheader,nounits'],check=True,capture_output=True,text=True,timeout=5).stdout
    boards=[]
    for line in output.splitlines():
        fields=[v.strip() for v in line.split(',')]
        require(len(fields)==len(names),'Malformed GPU snapshot')
        value=dict(zip(names,fields))
        if value['uuid'] in uuids:
            boards.append(value)
    owners=subprocess.run(['nvidia-smi','--query-compute-apps=pid,gpu_uuid,used_gpu_memory',
        '--format=csv,noheader,nounits'],check=True,capture_output=True,text=True,timeout=5).stdout
    processes=[]
    for line in owners.splitlines():
        fields=[v.strip() for v in line.split(',')]
        if len(fields)==3 and fields[1] in uuids:
            processes.append({'pid':int(fields[0]),'uuid':fields[1],'used_gpu_memory_mib':fields[2]})
    require(len(boards)==6 and {v['uuid'] for v in boards}==set(uuids),'Snapshot GPU reservation identities differ')
    require(all(v['pid']==os.getpid() for v in processes),'Competing process on a reserved training GPU')
    return {'utc':datetime.now(timezone.utc).isoformat(),'training_boards':boards,'compute_processes':processes}


def time_block(torch,device,operation,arm,cycle,position,iterations):
    start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize(device)
    began=time.perf_counter();start.record()
    for _ in range(iterations):
        result=operation()
        del result
    end.record();end.synchronize()
    elapsed=(time.perf_counter()-began)*1000
    return {'arm':arm,'cycle':cycle,'position':position,'iterations':iterations,
        'cuda_event_ms':start.elapsed_time(end),'synchronized_wall_ms':elapsed}


def run_case(torch,safe_open,norm_class,kernel,fixture,case,device,plan):
    metadata=case['capture_metadata'];module=metadata['module']
    with safe_open(fixture,framework='pt',device='cpu') as file:
        logical_x=file.get_tensor(module+'.X');logical_g=file.get_tensor(module+'.gY')
        logical_w=file.get_tensor(module+'.W') if metadata['with_scale'] else None
    require(logical_x.shape == logical_g.shape == tuple(metadata['shape'])
            and logical_x.dtype == logical_g.dtype == torch.bfloat16,'Loaded logical fixture differs')
    value=torch.empty_strided(metadata['shape'],metadata['stride'],dtype=torch.bfloat16,device=device)
    incoming=torch.empty_strided(metadata['shape'],metadata['incoming_stride'],dtype=torch.bfloat16,device=device)
    value.copy_(logical_x);incoming.copy_(logical_g);value.requires_grad_(True)
    native=norm_class(metadata['shape'][-1],eps=metadata['eps'],with_scale=metadata['with_scale']).to(device,dtype=torch.bfloat16)
    native.requires_grad_(False)
    if metadata['with_scale']:
        require(logical_w.shape == (metadata['shape'][-1],) and logical_w.dtype == torch.bfloat16,'Loaded frozen W differs')
        native.weight.copy_(logical_w.to(device));weight=native.weight
        require(weight.requires_grad is False,'Native weight-gradient scope changed')
    else:
        require(not hasattr(native,'weight'),'Unscaled native norm unexpectedly has W');weight=None
    require(value.stride()==tuple(metadata['stride']) and incoming.stride()==tuple(metadata['incoming_stride']),
            'Original logical layout restoration differs')
    packing={'X_is_contiguous':value.is_contiguous(),'gY_is_contiguous':incoming.is_contiguous(),
        'X_contiguous_same_storage':value.contiguous().data_ptr()==value.data_ptr(),
        'gY_contiguous_same_storage':incoming.contiguous().data_ptr()==incoming.data_ptr(),
        'candidate_packing_in_every_complete_call':True}
    calls={'native':0,'candidate':0}
    def native_call():
        calls['native']+=1
        output=native(value)
        gradient=torch.autograd.grad(output,value,incoming,retain_graph=False,create_graph=False)[0]
        return output,gradient
    def candidate_call():
        calls['candidate']+=1
        packed_x=value.contiguous();packed_g=incoming.contiguous()
        output,mean,rstd=kernel.forward(packed_x,weight,metadata['eps'])
        gradient=kernel.backward(packed_x,packed_g,weight,mean,rstd)
        return output,gradient
    operations={'native':native_call,'candidate':candidate_call}
    torch.cuda.reset_peak_memory_stats(device)
    # Compilation/setup/warmup is explicitly outside steady complete-call timing.
    warmup_began=time.perf_counter()
    for _ in range(plan['warmups_per_arm']):
        for arm in SCHEDULE[:2]:
            output,gradient=operations[arm]()
            require(output.shape==gradient.shape==value.shape and output.dtype==gradient.dtype==torch.bfloat16,
                    'Complete operation output boundary differs')
            del output,gradient
    torch.cuda.synchronize(device)
    warmup_seconds=time.perf_counter()-warmup_began
    blocks=[];stopped=False
    for cycle in range(plan['ABBA_cycles']):
        for position,arm in enumerate(SCHEDULE):
            blocks.append(time_block(torch,device,operations[arm],arm,cycle,position,plan['iterations_per_block']))
        if cycle==0 and clearly_slower(blocks):
            stopped=True;break
    require(value.grad is None and (weight is None or weight.grad is None),'Timing mutated leaf gradient buffers')
    peak=torch.cuda.max_memory_allocated(device)
    require(peak<=plan['max_allocator_GiB']*2**30,'Allocator cap exceeded')
    require(calls=={arm:plan['warmups_per_arm']+len(blocks)//2*plan['iterations_per_block'] for arm in calls},
            'Complete operation call count differs')
    return {'kind':case['kind'],'module':module,'shape':metadata['shape'],'input_stride':list(value.stride()),
        'incoming_stride':list(incoming.stride()),'with_scale':metadata['with_scale'],'eps':metadata['eps'],
        'packing':packing,'calls':calls,'warmup_and_compile_seconds':warmup_seconds,'peak_allocator_bytes':peak,
        'blocks':blocks,'summary':summarize(blocks,plan['iterations_per_block']),
        'early_stopped_clearly_slower':stopped,'weight_gradients':False,'optimizer_or_training_calls':0}


def execute(plan,output):
    require(os.environ.get('CUDA_VISIBLE_DEVICES','').split(',')==plan['uuids'],'Require exclusive six ordered training UUIDs')
    require(plan['reserved_physical_GPUs']==list(range(6)) and plan['execution_order']==[2,1]
            and plan['iterations_per_block']==128 and plan['ABBA_cycles']==3 and plan['warmups_per_arm']==4,
            'Fixed reservation/timing protocol differs')
    prerequisite=accuracy_gate(plan)
    capture=read(plan['capture_admission']['path'])
    require(sha(plan['capture_admission']['path'])==CAPTURE_SHA and sha(plan['fixture'])==FIXTURE_SHA,
            'Pinned admitted capture/input bytes differ')
    admit_metadata(plan,capture)
    before=snapshot(plan['uuids'])
    progress={'schema':'e2b_fused_norm_timing_runtime_v2','status':'IN_PROGRESS','automatic_promotion':False,
        'kernel_sha256':KERNEL_SHA,'fixture_sha256':FIXTURE_SHA,'snapshot_before':before,'devices':[]}
    progress_path=output/'norm-timing-runtime.json'
    progress_path.write_text(json.dumps(progress,indent=2,allow_nan=False)+'\n')
    import torch
    from safetensors import safe_open
    from transformers.models.gemma4.modeling_gemma4 import Gemma4RMSNorm
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    require(torch.cuda.device_count()==6,'Six reserved CUDA-visible boards required')
    spec=importlib.util.spec_from_file_location('sealed_fused_norm_timing',plan['kernel'])
    kernel=importlib.util.module_from_spec(spec);spec.loader.exec_module(kernel)
    devices=[]
    for physical in plan['execution_order']:
        torch.cuda.set_device(physical)
        capability=tuple(torch.cuda.get_device_capability(physical))
        require(capability==tuple(plan['device_capabilities'][str(physical)]),'Requested SM89/SM120 board differs')
        record={'physical_GPU':physical,'UUID':plan['uuids'][physical],'device_name':torch.cuda.get_device_name(physical),
            'capability':list(capability),'snapshot_before':snapshot(plan['uuids']),'cases':[],
            'numerical_scope':'Independent architecture-specific four-case sampled accuracy prerequisite; no whole-input/training qualification.'}
        progress['devices'].append(record)
        for case in plan['cases']:
            record['cases'].append(run_case(torch,safe_open,Gemma4RMSNorm,kernel,plan['fixture'],case,physical,plan))
            torch.cuda.synchronize(physical);torch.cuda.empty_cache()
            progress_path.write_text(json.dumps(progress,indent=2,allow_nan=False)+'\n')
        record['snapshot_after']=snapshot(plan['uuids']);devices.append(record)
        progress_path.write_text(json.dumps(progress,indent=2,allow_nan=False)+'\n')
    progress['status']='COMPLETED'
    progress_path.write_text(json.dumps(progress,indent=2,allow_nan=False)+'\n')
    return {'schema':'e2b_fused_norm_complete_timing_v2','created_utc':datetime.now(timezone.utc).isoformat(),
        'status':'CONTROLLED_OPERATION_TIMING_COMPLETED','automatic_promotion':False,'training_calls':0,
        'kernel_sha256':KERNEL_SHA,'capture_admission_sha256':CAPTURE_SHA,'fixture_sha256':FIXTURE_SHA,
        'accuracy_prerequisite':prerequisite,'reserved_physical_GPUs':list(range(6)),'execution_order':[2,1],
        'complete_cost':'Native original forward+torch.autograd.grad localVJP; candidate contiguous packing+forward+manualVJP+allocations/statistics. Events include launch/stream gaps; synchronized wall adds Python dispatch/autograd and end synchronization.',
        'timing_protocol':{'ABBA_schedule':list(SCHEDULE),'iterations_per_block':128,'planned_ABBA_cycles':3,
            'warmups_per_arm':4,'earlystop':'After first cycle only when both C blocks >1.25*slowest N block for BOTH event and wall durations.'},
        'snapshot_before':before,'devices':devices,'snapshot_after':snapshot(plan['uuids']),
        'limits':['Compilation/fixture upload/setup/warmup excluded from steady complete-call blocks and retained separately; total receipt cost bounded120s.',
            'No model/DDP/backward integration, energy-to-quality result or training-best promotion.',
            'Each target architecture requires its own sampled numerical admission; no universal error or training qualification.',
            'No precision/numerical gate change; original unrelated strict/profile cost and coverage failures remain retained.']}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path);parser.add_argument('--output',type=Path)
    parser.add_argument('--run',action='store_true');args=parser.parse_args()
    if not args.run:
        print(json.dumps({'status':'prepared_only','GPU_calls':0,'automatic_promotion':False}));return
    require(args.plan and args.output,'Declare admitted plan and exclusive output')
    plan=read(args.plan)
    require(plan['schema']=='e2b_fused_norm_timing_preparation_v2' and plan['dispatch_admitted'] is True,
            'Prepared timing has no dispatch admission')
    # Accuracy admission fails before any GPU/context/snapshot/framework call.
    accuracy_gate(plan)
    for path,digest in plan['source_sha256'].items():
        require(sha(path)==digest,'Pinned timing source changed: '+path)
    require(plan['CPU_affinity_mode']=='inherit_queue_exact_two' and len(os.sched_getaffinity(0))==2,
            'Exactly two inherited queue CPU cores required')
    began,stop=time.monotonic(),threading.Event()
    def guard():
        while not stop.wait(.1):
            if time.monotonic()-began>112 or resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024>4*2**30:
                os._exit(86)
    watcher=threading.Thread(target=guard,daemon=True);watcher.start()
    try:
        args.output.mkdir(parents=True,exist_ok=False)
        os.environ['TRITON_CACHE_DIR']=str(args.output/'triton-cache')
        report=execute(plan,args.output)
        report['JIT_artifacts']={str(path.relative_to(args.output)):{'sha256':sha(path),'bytes':path.stat().st_size}
            for path in sorted((args.output/'triton-cache').rglob('*')) if path.is_file()}
        report['plan_sha256']=sha(args.plan)
        report['CPU_resources']={'affinity':sorted(os.sched_getaffinity(0)),'max_threads':2,
            'wall_seconds':time.monotonic()-began,'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
            'RAM_cap_GiB':4,'worker_timeout_seconds':112}
        path=args.output/'norm-timing.json'
        with path.open('x') as stream:json.dump(report,stream,indent=2,allow_nan=False);stream.write('\n')
        print(json.dumps({'status':report['status'],'output':str(path),'sha256':sha(path),
            'CPU_resources':report['CPU_resources']}))
    finally:
        stop.set();watcher.join(timeout=1)


if __name__=='__main__':
    main()
