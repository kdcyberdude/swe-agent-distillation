"""Default-off controlled complete-API paired BF16 multiply timing.

All six training GPUs are reserved, only physical2 then physical1 execute.
Both architectures must independently pass the full-byte operation readout.
"""
import argparse
from datetime import datetime,timezone
import importlib.util
import json
import os
from pathlib import Path
import resource
import threading
import time

from e2b_fused_norm_timing_v2_resume_20261008 import require,read,sha,summarize,clearly_slower,snapshot,time_block,SCHEDULE
from e2b_paired_mul_operation_resume_20261008 import checked_metadata

HERE=Path(__file__).resolve().parent
KERNEL_SHA='c3560f254a573116a659201f7cde60805ff53f0f75eeee887392412b616257bc'
CAPTURE_SHA='9f5fd8e6b09130d0a67eb7dc14cd76768d216b1bf0334eade52d13fb5fa1944a'
FIXTURE_SHA='22fb1b2c5816ba0e9c47c86ce8a70ee84eb19c1db317e1aa1bbb7659a31defbc'
SHAPE=[1,7892,6144]


def capture_gate(plan):
    binding=plan['capture_admission']
    require(binding and binding['sha256']==CAPTURE_SHA and sha(binding['path'])==CAPTURE_SHA,'Independently admitted original capture required')
    capture=read(binding['path']);fixture=capture['fixture']
    require(capture['schema']=='e2b_native_mlp_mul_capture_readout_v1'
            and capture['status']=='NATIVE_MLP_MUL_FIXTURES_SOURCE_AND_TRAJECTORY_ADMITTED'
            and capture['eligible_for_paired_mul_operation'] is True and capture['candidate_arithmetic_qualified'] is False
            and capture['automatic_promotion'] is False and capture['case']==plan['case']
            and plan['fixture']=={'path':fixture['path'],'sha256':FIXTURE_SHA,'header_sha256':fixture['header_sha256']},
            'Original capture/input/geometry scope differs')
    checked_metadata(capture['case'],fixture['tensors'])
    return capture


def accuracy_gate(plan):
    binding=plan['accuracy_admission']
    require(isinstance(binding,dict) and binding['path'] and binding['sha256'],
            'Independent both-architecture full-byte admission required before GPU timing')
    require(sha(binding['path'])==binding['sha256'],'Independent operation readout bytes differ')
    value=read(binding['path'])
    require(value['schema']=='e2b_paired_mul_operation_readout_v2' and value['status']=='FULL_BF16_BYTES_EXACT_OPERATION_ADMITTED'
            and value['both_architectures_all_required_gates_pass'] is True and value['eligible_for_component_timing'] is True
            and value['native_qualified'] is True and value['candidate_qualified'] is True
            and value['candidate_kernel_sha256']==KERNEL_SHA and value['capture_admission_sha256']==CAPTURE_SHA
            and value['fixture_sha256']==FIXTURE_SHA and value['original_FP32_compiled_gate']=='FAIL_RETAINED'
            and value['evidence_sha256'][plan['accuracy_reader']]==plan['accuracy_reader_sha256']
            and set(value['devices'])=={'2','1'},'Independent full-byte exact accuracy has not qualified both architectures')
    for physical in (2,1):
        device=value['devices'][str(physical)]
        require(device['physical_GPU']==physical and device['GPU_UUID']==plan['uuids'][physical]
                and device['GPU_capability']==plan['device_capabilities'][str(physical)]
                and device['native_qualified'] is True and device['candidate_qualified'] is True
                and device['eligible_for_component_timing'] is True
                and all(device['full_comparisons'].values()) and len(device['full_comparisons'])==6
                and all(device['finite'].values()) and len(device['finite'])==4,
                'This physical architecture lacks independent full-byte qualification')
    return {'path':binding['path'],'sha256':binding['sha256'],'scope':'Independent full original gA/gU plus native/candidate byte equality on BOTH SM89/SM120; no training qualification.'}


def protocol(plan):
    require(plan['reserved_physical_GPUs']==list(range(6)) and plan['execution_order']==[2,1]
            and plan['iterations_per_block']==128 and plan['ABBA_cycles']==3 and plan['warmups_per_arm']==4
            and plan['CPU_affinity_mode']=='inherit_queue_exact_two'
            and plan['resources']=={'cpu_threads':2,'worker_threads':1,'max_ram_gib':4,'timeout_seconds':180,
                'worker_timeout_seconds':170,'per_device_wall_seconds':90,
                'max_gpu_memory_mib':{'0':64,'1':2048,'2':2048,'3':64,'4':64,'5':64}}
            and plan['max_allocator_GiB']==1.5,'Fixed exclusive ABBA/resource protocol differs')


def complete_apis(incoming,activation,up,kernel,calls):
    def native_call():
        calls['native']+=1
        return incoming*up,incoming*activation
    def candidate_call():
        calls['candidate']+=1
        return kernel.backward(incoming.contiguous(),activation.contiguous(),up.contiguous())
    return {'native':native_call,'candidate':candidate_call}


def run_device(torch,safe_open,kernel,physical,plan):
    metadata=plan['case']['original_tensor_metadata']
    with safe_open(plan['fixture']['path'],framework='pt',device='cpu') as retained:
        logical={name:retained.get_tensor(name) for name in ('A','U','gZ')}
    operands={}
    for name,value in logical.items():
        require(list(value.shape)==SHAPE and value.dtype==torch.bfloat16,'Retained original operand boundary differs')
        actual=torch.empty_strided(SHAPE,metadata[name]['stride'],dtype=torch.bfloat16,device=physical)
        actual.copy_(value)
        require(list(actual.stride())==metadata[name]['stride'] and actual.requires_grad is False,'Original restored logical layout differs')
        operands[name]=actual
    del logical
    packing={}
    for name,value in operands.items():
        packed=value.contiguous()
        packing[name]={'original_stride':list(value.stride()),'packed_stride':list(packed.stride()),
            'materialized':packed.data_ptr()!=value.data_ptr(),'packing_in_every_candidate_call':True}
        del packed
    calls={'native':0,'candidate':0}
    operations=complete_apis(operands['gZ'],operands['A'],operands['U'],kernel,calls)
    torch.cuda.reset_peak_memory_stats(physical)
    began=time.perf_counter()
    for _ in range(4):
        for arm in ('native','candidate'):
            outputs=operations[arm]()
            require(isinstance(outputs,tuple) and len(outputs)==2
                    and all(list(value.shape)==SHAPE and value.dtype==torch.bfloat16 and value.requires_grad is False for value in outputs)
                    and outputs[0].data_ptr()!=outputs[1].data_ptr()
                    and all(output.data_ptr()!=value.data_ptr() for output in outputs for value in operands.values()),
                    'Complete fresh output API differs')
            del outputs
    torch.cuda.synchronize(physical);warmup=time.perf_counter()-began
    blocks=[];stopped=False
    for cycle in range(3):
        for position,arm in enumerate(SCHEDULE):
            blocks.append(time_block(torch,physical,operations[arm],arm,cycle,position,128))
        if cycle==0 and clearly_slower(blocks):stopped=True;break
    require(calls=={arm:4+len(blocks)//2*128 for arm in calls} and all(value.grad is None for value in operands.values()),
            'Call count or gradient buffers changed')
    peak=torch.cuda.max_memory_allocated(physical)
    require(0<peak<=1.5*2**30,'GPU allocator cap exceeded')
    return {'shape':SHAPE,'elements_per_output':7892*6144,'packing':packing,'calls':calls,
        'warmup_and_compile_seconds':warmup,'peak_allocator_bytes':peak,'blocks':blocks,
        'summary':summarize(blocks,128),'early_stopped_clearly_slower':stopped,
        'autograd_calls':0,'optimizer_or_training_calls':0,'complete_outputs_per_call':2}


def execute(plan,output,active):
    require(os.environ.get('CUDA_VISIBLE_DEVICES','').split(',')==plan['uuids'],'Exclusive six ordered training UUIDs required')
    prerequisite=accuracy_gate(plan);capture_gate(plan)
    require(sha(plan['fixture']['path'])==FIXTURE_SHA,'Admitted fixture bytes changed')
    before=snapshot(plan['uuids'])
    import torch
    from safetensors import safe_open
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.set_grad_enabled(False)
    require(torch.cuda.device_count()==6 and str(torch.__version__)==plan['torch_version']
            and torch.version.git_version==plan['torch_commit'],'Six-board/pinned native Torch runtime differs')
    spec=importlib.util.spec_from_file_location('_sealed_paired_mul_timing',plan['kernel'])
    kernel=importlib.util.module_from_spec(spec);spec.loader.exec_module(kernel)
    require(str(kernel.triton.__version__)==plan['triton_version'],'Pinned Triton runtime differs')
    progress={'schema':'e2b_paired_mul_timing_runtime_v1','status':'IN_PROGRESS','snapshot_before':before,
        'kernel_sha256':KERNEL_SHA,'fixture_sha256':FIXTURE_SHA,'devices':[],'automatic_promotion':False}
    progress_path=output/'paired-mul-timing-runtime.json'
    for physical in (2,1):
        active.update(physical_GPU=physical,started=time.monotonic())
        torch.cuda.set_device(physical);properties=torch.cuda.get_device_properties(physical)
        require(list(torch.cuda.get_device_capability(physical))==plan['device_capabilities'][str(physical)]
                and str(properties.uuid).removeprefix('GPU-').lower()==plan['uuids'][physical].removeprefix('GPU-').lower(),
                'Actual physical architecture/UUID differs')
        torch.cuda.set_per_process_memory_fraction(1.5*2**30/properties.total_memory,physical)
        record={'physical_GPU':physical,'UUID':plan['uuids'][physical],'actual_CUDA_UUID':str(properties.uuid),
            'capability':plan['device_capabilities'][str(physical)],'snapshot_before':snapshot(plan['uuids'])}
        record.update(run_device(torch,safe_open,kernel,physical,plan))
        torch.cuda.synchronize(physical);torch.cuda.empty_cache()
        record['device_wall_seconds']=time.monotonic()-active['started'];require(record['device_wall_seconds']<=90,'Per-device wall cap exceeded')
        record['snapshot_after']=snapshot(plan['uuids']);progress['devices'].append(record)
        progress_path.write_text(json.dumps(progress,indent=2,allow_nan=False)+'\n')
        active.update(physical_GPU=None,started=None)
    progress['status']='COMPLETED';progress_path.write_text(json.dumps(progress,indent=2,allow_nan=False)+'\n')
    return {'schema':'e2b_paired_mul_complete_timing_v1','status':'CONTROLLED_OPERATION_TIMING_COMPLETED',
        'created_utc':datetime.now(timezone.utc).isoformat(),'kernel_sha256':KERNEL_SHA,'capture_admission_sha256':CAPTURE_SHA,
        'fixture_sha256':FIXTURE_SHA,'accuracy_prerequisite':prerequisite,'reserved_physical_GPUs':list(range(6)),
        'execution_order':[2,1],'snapshot_before':before,'devices':progress['devices'],'snapshot_after':snapshot(plan['uuids']),
        'Torch_version':str(torch.__version__),'Torch_commit':torch.version.git_version,
        'Torch_threads':torch.get_num_threads(),'Torch_interop_threads':torch.get_num_interop_threads(),
        'Triton_version':str(kernel.triton.__version__),'original_FP32_compiled_gate':'FAIL_RETAINED',
        'timing_protocol':{'ABBA_schedule':list(SCHEDULE),'iterations_per_block':128,'planned_ABBA_cycles':3,'warmups_per_arm':4,
            'earlystop':'First cycle only, both candidate blocks >1.25*slowest native in BOTH event+wall.'},
        'complete_cost':'Native tuple(gZ*U,gZ*A), two fresh BF16 output allocations; candidate percall contiguous packing+kernel.backward and two fresh outputs. CUDAevents include launch/stream gaps; synchronized wall includes Python dispatch/allocation/endwait.',
        'training_calls':0,'automatic_promotion':False,
        'limits':['Steady complete-call timing excludes fixture upload/compile/setup/warmup, retained separately within90s perdevice/180s pair.',
            'No autograd installation, full-training scheduler/state/quality evidence or training-best promotion.',
            'Both architecture-specific independent full-byte primitive gates required; original narrow nativeNorm incoming only, no wider/newincoming claim.']}


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--plan',type=Path);parser.add_argument('--output',type=Path)
    parser.add_argument('--run',action='store_true');args=parser.parse_args()
    if not args.run:
        print(json.dumps({'status':'prepared_only','GPU_calls':0,'Torch_imports':0,'tensor_payload_reads':0,'automatic_promotion':False}));return
    require(args.plan and args.output,'Declare admitted timing plan and fresh output')
    plan=read(args.plan);require(plan['schema']=='e2b_paired_mul_timing_preparation_v1' and plan['dispatch_admitted'] is True,'Prepared timing has no dispatch admission')
    protocol(plan);accuracy_gate(plan);capture_gate(plan)
    for name,digest in plan['source_sha256'].items():require(sha(name)==digest,'Pinned timing source changed: '+name)
    require(sha(plan['kernel'])==KERNEL_SHA and len(os.sched_getaffinity(0))==2,'Frozen kernel/exactly two inherited queue CPU cores required')
    began,stop,active=time.monotonic(),threading.Event(),{'physical_GPU':None,'started':None}
    def guard():
        while not stop.wait(.1):
            device_started=active['started']
            if (time.monotonic()-began>170 or resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024>4*2**30
                    or device_started is not None and time.monotonic()-device_started>90):os._exit(86)
    watcher=threading.Thread(target=guard,daemon=True);watcher.start()
    try:
        args.output.mkdir(parents=True,exist_ok=False);os.environ['TRITON_CACHE_DIR']=str(args.output/'triton-cache')
        report=execute(plan,args.output,active)
        report['JIT_artifacts']={str(path.relative_to(args.output)):{'sha256':sha(path),'bytes':path.stat().st_size}
            for path in sorted((args.output/'triton-cache').rglob('*')) if path.is_file()}
        report['plan_sha256']=sha(args.plan);report['CPU_resources']={'affinity':sorted(os.sched_getaffinity(0)),
            'max_threads':2,'wall_seconds':time.monotonic()-began,'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
            'RAM_cap_GiB':4,'worker_timeout_seconds':170,'per_device_timeout_seconds':90}
        with (args.output/'paired-mul-timing.json').open('x') as stream:json.dump(report,stream,indent=2,allow_nan=False);stream.write('\n')
        print(json.dumps({'status':report['status'],'output':str(args.output/'paired-mul-timing.json'),'CPU_resources':report['CPU_resources']}))
    finally:stop.set();watcher.join(timeout=1)


if __name__=='__main__':main()
