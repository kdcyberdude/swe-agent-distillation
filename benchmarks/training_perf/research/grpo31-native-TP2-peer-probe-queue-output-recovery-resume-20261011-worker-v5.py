#!/usr/bin/env python3
"""Default-off no-model TP2 native collective visibility diagnostic."""
import argparse, ctypes, hashlib, json, os, re, stat, sys, time
from datetime import timedelta
from pathlib import Path
from uuid import UUID
ROOT=Path('/home/kd/Desktop/proj/gemma_swe')
PREFIX=ROOT/'benchmarks/training_perf/research/grpo31-native-TP2-peer-probe-queue-output-recovery-resume-20261011-'
PREP=Path(str(PREFIX)+'preparation-v5.json')
PAIR=['GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4','GPU-5e863c21-e0f3-44d3-5f6e-806a9e1efb67']
LIMITS={'wall_seconds':45,'CPUs':4,'RAM_GiB':4,'GPU_memory_MiB_each':2048,'artifacts_MiB':2}
RETAINED=[]

def require(ok,msg):
    if not ok: raise ValueError(msg)

def snapshot(p):
    s=p.stat(); return [s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns]

def read_json(p,expected=None):
    p=Path(p); require(p.is_absolute() and p==p.resolve(),'Canonical metadata path')
    s=p.lstat(); require(stat.S_ISREG(s.st_mode) and s.st_size<=2*1024*1024,'Bounded regular metadata')
    before=snapshot(p); b=p.read_bytes(); require(snapshot(p)==before and len(b)==s.st_size,'Stable metadata')
    if expected: require({'bytes':len(b),'sha256':hashlib.sha256(b).hexdigest()}==expected,'Exact metadata pin')
    d=json.loads(b); require(isinstance(d,dict),'Metadata object'); return d

def pin(p):
    b=Path(p).read_bytes(); return {'bytes':len(b),'sha256':hashlib.sha256(b).hexdigest()}

def authority(d,prep,now,boot,rank,parent,parent_start):
    require(d.get('schema')=='grpo31_native_TP2_peer_probe_root_permit_v1' and d.get('root_authorized') is True,'Fresh root diagnostic authority')
    require(d.get('pair_UUIDs')==PAIR and d.get('physical_GPUs')==[0,1] and d.get('excluded_GPU')==6,'Exact disjoint 5090 pair')
    require(d.get('limits')==LIMITS and d.get('preparation')==dict(path=str(PREP),**pin(PREP)) and d.get('worker')==dict(path=str(Path(__file__).resolve()),**pin(__file__)),'Exact source/cost identity')
    require(d.get('boot_id')==boot and isinstance(d.get('issued_unix'),(int,float)) and isinstance(d.get('expires_unix'),(int,float)) and 0<=now-d['issued_unix']<=60 and now<d['expires_unix']<=d['issued_unix']+105,'Current boot and bounded authority lifetime')
    require(rank in (0,1) and d.get('torchrun_parent_pid')==parent and d.get('torchrun_parent_start_ticks')==parent_start and d.get('job_label')==prep['job_label'],'Exact child and job identity')
    require(d.get('diagnostic_only') is True and d.get('no_model') is True and d.get('no_CPU_tensor_transport') is True,'Diagnostic scope')
    for key in ('lease','owner','cost','source_review','libraries'):
        ref=d.get(key); require(isinstance(ref,dict) and set(ref)=={'path','bytes','sha256'},'Required root evidence '+key)
    require(d.get('result_directory')==str(ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/prep['job_label']/'worker'),'Canonical result directory')
    return d

def canonical_device_uuid(value,native_type):
    text=str(value)
    require(type(value) is str or type(value) is native_type,'String or actual Torch _CUuuid object only')
    require(re.fullmatch(r'(?:GPU-)?[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}',text) is not None,'Full hardware UUID syntax, no aliases')
    bare=text[4:] if text.startswith('GPU-') else text
    canonical=str(UUID(bare))
    if type(value) is native_type:
        data=value.bytes
        require(type(data) is list and len(data)==16 and all(type(n) is int and 0<=n<=255 for n in data),'Actual native 16-byte UUID')
        from_bytes=str(UUID(bytes=bytes(data)))
        require(text==from_bytes==canonical,'Pinned native lowercase formatter agrees with all16 bytes')
    return 'GPU-'+canonical

def preflight(args):
    require(args.run and os.environ.get('GRPO31_TP2_PEER_PROBE')=='1','Explicit default-off probe opt-in')
    require(os.environ.get('WORLD_SIZE')=='2' and os.environ.get('LOCAL_WORLD_SIZE')=='2' and os.environ.get('RANK')==os.environ.get('LOCAL_RANK'),'Exact two local ranks')
    require(os.environ.get('CUDA_VISIBLE_DEVICES') in (','.join(PAIR),'0,1'),'Exact ordered pair visibility')
    for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        require(os.environ.get(k)=='1','One math thread '+k)
    prep=read_json(PREP); d=read_json(args.permit,{'bytes':args.permit_bytes,'sha256':args.permit_sha256})
    rank=int(os.environ['RANK']); boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    parent_start=int(Path(f'/proc/{os.getppid()}/stat').read_text().rsplit(')',1)[1].split()[19])
    authority(d,prep,time.time(),boot,rank,os.getppid(),parent_start)
    require(sum(r['bytes'] for r in prep['source_sha256'].values())<=64*1024*1024,'Bounded source map')
    for p,want in prep['source_sha256'].items():
        q=Path(p); require(q==q.resolve() and q.stat().st_size<=32*1024*1024 and pin(q)==want,'Frozen source '+p)
    refs={k:read_json(d[k]['path'],{x:d[k][x] for x in ('bytes','sha256')}) for k in ('lease','owner','cost','source_review','libraries')}
    for k in ('lease','owner','cost'):
        r=refs[k]; require(r.get('passed') is True and r.get('job_label')==d['job_label'] and r.get('boot_id')==boot and r.get('pair_UUIDs')==PAIR and r.get('limits')==LIMITS and r.get('run_id')==d.get('run_id') and r.get('expires_unix')==d['expires_unix'],'Exact current root '+k)
    require(refs['lease'].get('exclusive') is True and refs['lease'].get('active') is True and refs['owner'].get('torchrun_parent_pid')==os.getppid() and refs['owner'].get('torchrun_parent_start_ticks')==parent_start,'Live exclusive pair/parent evidence')
    require(refs['source_review'].get('source_review_passed') is True and refs['source_review'].get('blockers')==[] and refs['source_review'].get('reviewed_source_sha256',{}).get(str(Path(__file__).resolve()))==pin(__file__),'Independent exact worker review')
    require(refs['libraries'].get('passed') is True and refs['libraries'].get('job_label')==d['job_label'] and set(refs['libraries'].get('libraries',{}))=={'vllm_C','nccl','cuda_driver'},'Root hashed installed libraries')
    for r in refs['libraries']['libraries'].values():
        require(isinstance(r,dict) and Path(r['path'])==Path(r['path']).resolve() and snapshot(Path(r['path']))==r['stat'] and len(r['sha256'])==64,'Current library stat/provenance')
    require(os.environ.get('VLLM_NCCL_SO_PATH')==refs['libraries']['libraries']['nccl']['path'],'Exact native NCCL binding')
    for k,want in prep['native_environment'].items(): require(os.environ.get(k,want)==want,'Unchanged native backend switch '+k)
    out=Path(d['result_directory']); require(out==out.resolve() and out.is_dir() and not (out/f'rank{rank}.json').exists() and not (out/f'rank{rank}-failure.json').exists(),'Create-only rank evidence')
    cache=out/'native-peer-cache'; os.environ['VLLM_CACHE_ROOT']=str(cache)
    require(not cache.exists(),'Fresh native peer cache; no historical result reuse') if rank==0 else None
    os.environ['VLLM_NO_USAGE_STATS']='1'; os.environ['VLLM_DO_NOT_TRACK']='1'
    return d,prep,refs,rank,out

def observer(comm,torch):
    trace=[]; restore=[]
    def wrap(obj,name,label):
        original=getattr(obj,name)
        def call(*a,**k):
            result=original(*a,**k)
            if result is not None or label=='TORCH_NCCL': trace.append(label)
            return result
        setattr(obj,name,call); restore.append((obj,name,original))
    for attr,name,label in [('qr_comm','quick_all_reduce','QUICK'),('fi_pcie_ipc_ar_comm','all_reduce','FLASHINFER_PCIE_IPC'),('fi_ar_comm','all_reduce','FLASHINFER'),('aiter_ar_comm','custom_all_reduce','AITER'),('ca_comm','custom_all_reduce','CUSTOM'),('symm_mem_comm','all_reduce','SYMM_MEM'),('pynccl_comm','all_reduce','PYNCCL')]:
        obj=getattr(comm,attr,None)
        if obj is not None: wrap(obj,name,label)
    wrap(torch.distributed,'all_reduce','TORCH_NCCL')
    # Installed dispatch calls this operator directly rather than a communicator.
    if hasattr(torch.ops.vllm,'all_reduce_symmetric_with_copy'): wrap(torch.ops.vllm,'all_reduce_symmetric_with_copy','NCCL_SYMM_MEM')
    return trace,restore

def restore_observer(items):
    for obj,name,original in reversed(items): setattr(obj,name,original)

def successful_backend(trace,start):
    choices=trace[start:]; require(len(choices)==1,'Exactly one successful native backend: '+repr(choices)); return choices[0]

def retire(torch,group,graphs,comm,restore):
    # If a join throws, do not retire graph addresses/IPC storage or call close.
    torch.cuda.synchronize(); torch.distributed.barrier(group=group.cpu_group)
    restore_observer(restore); graphs.clear()
    comm.ca_comm.close(); group.destroy()


def execute(d,prep,refs,rank,out):
    import torch
    import torch.distributed as dist
    from vllm.distributed import parallel_state as ps
    from vllm.platforms.interface import set_assigned_physical_gpu_ids
    set_assigned_physical_gpu_ids([0,1])
    import vllm._C_stable_libtorch as native_C
    require(str(Path(native_C.__file__).resolve())==refs['libraries']['libraries']['vllm_C']['path'],'Installed native op module origin')
    torch.set_num_threads(1); require(torch.cuda.device_count()==2,'Only the pair visible')
    torch.cuda.set_device(rank); props=torch.cuda.get_device_properties(rank)
    actual_uuid=props.uuid
    normalized_uuid=canonical_device_uuid(actual_uuid,torch._C._CUuuid)
    device_uuid=dict(raw_type=type(actual_uuid).__module__+'.'+type(actual_uuid).__qualname__,
        raw_text=str(actual_uuid),normalized=normalized_uuid,
        raw_bytes=list(actual_uuid.bytes) if type(actual_uuid) is torch._C._CUuuid else None)
    require(normalized_uuid==PAIR[rank] and (props.major,props.minor)==(12,0),'Fresh rank/card UUID')
    driver=ctypes.CDLL(refs['libraries']['libraries']['cuda_driver']['path'])
    driver.cuDeviceGetP2PAttribute.argtypes=[ctypes.POINTER(ctypes.c_int),ctypes.c_int,ctypes.c_int,ctypes.c_int]
    capability={}
    for attr,label in [(2,'access_supported'),(3,'native_atomics_supported')]:
        value=ctypes.c_int(); require(driver.cuDeviceGetP2PAttribute(ctypes.byref(value),attr,rank,1-rank)==0,'Fresh driver capability query'); capability[label]=value.value
    require(capability=={'access_supported':1,'native_atomics_supported':0},'Direct access with no native peer atomics')
    ps.init_distributed_environment(world_size=2,rank=rank,local_rank=rank,backend='nccl',timeout=timedelta(seconds=15))
    group=ps.GroupCoordinator([[0,1]],rank,'nccl',use_device_communicator=True,group_name='tp')
    comm=group.device_communicator
    require(comm.__class__.__module__=='vllm.distributed.device_communicators.cuda_communicator','Exact installed CUDA dispatcher')
    require(comm.ca_comm is not None and not comm.ca_comm.disabled and comm.pynccl_comm is not None and not comm.pynccl_comm.disabled,'Actual native IPC custom and NCCL controls enabled')
    require(str(Path(comm.pynccl_comm.nccl.lib._name).resolve())==refs['libraries']['libraries']['nccl']['path'],'Loaded NCCL origin')
    trace,restore=observer(comm,torch); graphs=[]; records=[]; producer=torch.cuda.Stream(); consumer=torch.cuda.current_stream()
    RETAINED.extend([group,comm,graphs,producer,consumer,restore])
    deadline=time.monotonic()+30
    for dtype in (torch.bfloat16,torch.float32):
      for rows in (1,2,1024):
        shape=(rows,5376); idx=torch.arange(rows*5376,device='cuda',dtype=torch.float32).reshape(shape)
        x=torch.empty(shape,device='cuda',dtype=dtype); ready=torch.cuda.Event(); retained_ptr=x.data_ptr()
        def values(which,epoch): return ((idx.remainder(251 if which==0 else 239)-121+epoch*(which+1))/128).to(dtype)
        def fill(epoch):
            with torch.cuda.stream(producer): x.fill_(float('nan')); x.copy_(values(rank,epoch)); ready.record()
            consumer.wait_event(ready)
        def check(y,epoch):
            consumer.synchronize(); expected=(values(0,epoch).float()+values(1,epoch).float()).to(dtype)
            require(torch.isfinite(y).all().item() and torch.equal(y,expected),'Exact represented two-term result / readiness')
            require(x.data_ptr()==retained_ptr,'Stable input address')
            require(torch.cuda.memory_reserved()<=LIMITS['GPU_memory_MiB_each']*1024**2,'Bounded allocator storage')
        arms=[('native',group.all_reduce),('nccl_control',comm.pynccl_comm.all_reduce)]
        if rows<1024: arms.append(('ipc_custom_control',comm.ca_comm.custom_all_reduce))
        for label,call in arms:
            require(time.monotonic()<deadline,'Bounded probe execution')
            backends=[]
            for epoch in range(4):
                fill(epoch); start=len(trace); y=call(x); backend=successful_backend(trace,start); check(y,epoch); backends.append(backend)
            torch.cuda.synchronize(); dist.barrier(group=group.cpu_group)
            g=torch.cuda.CUDAGraph(); start=len(trace)
            with group.graph_capture() as ctx:
                with torch.cuda.graph(g,stream=ctx.stream): gy=call(x)
            captured_backend=successful_backend(trace,start); consumer.wait_stream(ctx.stream)
            graph_output_ptr=gy.data_ptr(); graphs.append((g,gy,x)); RETAINED.append((idx,x,ready,y,gy))
            for epoch in range(4,8):
                fill(epoch); g.replay(); check(gy,epoch); require(gy.data_ptr()==graph_output_ptr,'Stable graph output address')
            require(label!='ipc_custom_control' or captured_backend=='CUSTOM','Actual peer IPC load/store operation')
            records.append({'shape':list(shape),'dtype':str(dtype),'arm':label,'eager_backends':backends,'captured_backend':captured_backend,'eager_epochs':4,'graph_epochs':4,'unequal_coordinates':0,'stable_input_pointer':retained_ptr,'stable_graph_output_pointer':graph_output_ptr,'producer_event_consumer_wait':True})
    del g,gy
    retire(torch,group,graphs,comm,restore); ps.destroy_distributed_environment(); RETAINED.clear()
    return {'schema':'grpo31_native_TP2_peer_probe_result_v1','passed':True,'rank':rank,'physical_GPU':rank,'UUID':normalized_uuid,'actual_device_uuid':device_uuid,'card':props.name,'capability':capability,'records':records,'native_dispatch_source':prep['source_sha256'][str(ROOT/'benchmarks/.venv/lib/python3.12/site-packages/vllm/distributed/device_communicators/cuda_communicator.py')],'library_authority':d['libraries'],'retirement_after_device_and_peer_join':True,'diagnostic_only':True,'no_CPU_tensor_transport':True,'timing_measured':False,'selected_optional_backend_binary_closure_earned':False if any(r['captured_backend'] not in ('CUSTOM','PYNCCL','TORCH_NCCL','NCCL_SYMM_MEM') for r in records) else None,'compiled_custom_kernel_primary_source_equivalence_earned':False,'actor_fit_numerical_quality_fullcycle_qualified':False}

def write_once(p,d):
    b=(json.dumps(d,sort_keys=True,indent=2)+'\n').encode(); require(len(b)<=256*1024,'Bounded rank report')
    with p.open('xb') as f: f.write(b)

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--run',action='store_true'); parser.add_argument('--permit',required=True); parser.add_argument('--permit-bytes',type=int,required=True); parser.add_argument('--permit-sha256',required=True); a=parser.parse_args()
    d,prep,refs,rank,out=preflight(a)
    try: write_once(out/f'rank{rank}.json',execute(d,prep,refs,rank,out))
    except BaseException as error:
        write_once(out/f'rank{rank}-failure.json',{'schema':'grpo31_native_TP2_peer_probe_failure_v1','passed':False,'rank':rank,'error':repr(error),'resources_retained_until_process_exit':True,'qualified':False})
        # Avoid native destructors freeing peer buffers after a failed join.
        os._exit(2)
if __name__=='__main__': main()
