"""Causal calibration of unchanged native Marlin beside delayed PP broadcast."""
import argparse
from contextlib import contextmanager
from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time

from inference_adk_qat_attention_probe import IMAGE,sha,validate_device_identity
from inference_adk_qat_projection_probe import configure_precision,prepared_kernel

MODES=('standalone','pending','communication_complete')


def run_condition(mode,enqueue,wait,measure):
    if mode not in MODES:raise ValueError('Unknown causal control')
    if mode=='standalone':return measure()
    enqueue();pending=True
    try:
        if mode=='communication_complete':wait();pending=False
        return measure()
    finally:
        if pending:wait()


def receive(pipe,seconds=60):
    if not pipe.poll(seconds):raise TimeoutError('Bounded causal peer message expired')
    return pipe.recv()


@contextmanager
def world(rank):
    from vllm.config import DeviceConfig,ParallelConfig,VllmConfig,set_current_vllm_config
    from vllm.distributed import (init_distributed_environment,initialize_model_parallel,
        destroy_model_parallel,destroy_distributed_environment)
    config=VllmConfig(device_config=DeviceConfig(device='cuda'),parallel_config=ParallelConfig(
        tensor_parallel_size=1,pipeline_parallel_size=2,data_parallel_size=1,distributed_executor_backend='mp'))
    with set_current_vllm_config(config):
        try:
            init_distributed_environment(world_size=2,rank=rank,local_rank=rank,
                distributed_init_method='file:///work/world_init',backend='nccl',timeout=timedelta(seconds=60))
            initialize_model_parallel(tensor_model_parallel_size=1,pipeline_model_parallel_size=2)
            yield
        finally:
            destroy_model_parallel();destroy_distributed_environment()


def role(rank,spec,pipe):
    import torch
    import torch.distributed as dist
    from vllm.distributed.parallel_state import get_pp_group
    torch.set_num_threads(2);torch.cuda.set_device(rank);configure_precision()
    prop=torch.cuda.get_device_properties(rank);validate_device_identity(prop,spec['operation_gpu_uuids'][rank])
    torch.cuda.set_per_process_memory_fraction(8*2**30/prop.total_memory,rank)
    folder=Path('/work/results')
    (folder/f'role{rank}_identity.json').write_text(json.dumps(dict(rank=rank,pid=os.getpid(),UUID=str(prop.uuid),
        name=prop.name,capability=[prop.major,prop.minor],SMs=prop.multi_processor_count,
        torch_version=torch.__version__,CUDA=torch.version.cuda,NCCL=torch.cuda.nccl.version()),indent=2)+'\n')
    with world(rank),torch.inference_mode():
        group=get_pp_group().make_sibling_device_group(group_desc='pp_broadcast')
        stream=torch.cuda.Stream(device=rank);main=torch.cuda.current_stream(rank)
        token=torch.tensor([11,12,13,14,15,16] if rank==1 else [-1]*6,device=rank,dtype=torch.int32)
        # Warm the exact Torch NCCL broadcast/sibling-group route used by PPUtils.
        with torch.cuda.stream(stream):
            stream.wait_stream(main);dist.broadcast(token,src=1,group=group)
        stream.synchronize()
        assert token.cpu().tolist()==[11,12,13,14,15,16]
        if rank==1:
            records=[]
            while True:
                request=receive(pipe)
                if request['action']=='stop':break
                case=request['case'];delay=request['delay_seconds'];assert 0<=delay<=.1
                token.fill_(case+100);main.synchronize();before=time.monotonic_ns()
                pipe.send(dict(action='armed',case=case,before_ns=before))
                if request['mode']!='standalone':
                    time.sleep(delay);released=time.monotonic_ns()
                    with torch.cuda.stream(stream):
                        stream.wait_stream(main);dist.broadcast(token,src=1,group=group)
                    stream.synchronize()
                else:released=time.monotonic_ns()
                record=dict(action='done',case=case,delay_start_ns=before,producer_release_ns=released,
                    completed_ns=time.monotonic_ns(),mode=request['mode'])
                records.append(record);pipe.send(record)
            (folder/'producer.json').write_text(json.dumps(dict(completed=True,cases=records),indent=2)+'\n')
            return
        from safetensors import safe_open
        from safetensors.torch import save_file
        from vllm.model_executor.kernels.linear.mixed_precision.marlin import MarlinLinearKernel
        from vllm.model_executor.layers.quantization.utils.marlin_utils import USE_FP32_REDUCE_DEFAULT
        from vllm import envs
        if not USE_FP32_REDUCE_DEFAULT or envs.VLLM_MARLIN_USE_ATOMIC_ADD:raise ValueError('Preserve native FP32 reduction/no atomics')
        model=Path('/model');input_path=Path('/inputs/layer15.pt')
        assert sha(model/'config.json')==spec['model_config_sha256'] and sha(input_path)==spec['input_sha256']
        metadata=[dict(name=p.name,bytes=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns) for p in sorted(model.glob('*.safetensors'))]
        assert metadata==spec['weights']
        capture=torch.load(input_path,weights_only=True,map_location='cpu');x=capture['x']
        with safe_open(model/'model.safetensors',framework='pt',device='cpu') as file:
            packed,scales=[file.get_tensor('model.language_model.layers.15.mlp.down_proj'+suffix) for suffix in ('.weight_packed','.weight_scale')]
        assert x.dtype==torch.bfloat16 and x.shape==(1,21504) and tuple(packed.shape)==(5376,2688)
        kernel,layer=prepared_kernel(MarlinLinearKernel,packed,scales);del packed,scales
        saved={};controls={};cases=[];flush=torch.empty(256*1024**2,device='cuda',dtype=torch.uint8)
        for count in (1,1024):
            batch=x.to(rank).repeat(count,1)
            baseline=kernel.apply_weights(layer,batch).cpu()
            assert baseline.dtype==torch.bfloat16 and torch.isfinite(baseline).all()
            assert torch.equal(baseline,kernel.apply_weights(layer,batch).cpu())
            controls[count]=baseline;saved[f'M{count}.control']=baseline
            for repeat in range(3):
                order=MODES[repeat:]+MODES[:repeat]
                for mode in order:
                    case=len(cases);flush.fill_(repeat);main.synchronize()
                    request=dict(action='trial',case=case,mode=mode,delay_seconds=.1 if mode!='standalone' else 0.)
                    pipe.send(request);armed=receive(pipe);assert (armed['action'],armed['case'])==('armed',case)
                    begin,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                    enqueue_times={};name=f'gemma31b_causal_case{case}_M{count}_{mode}'
                    def enqueue():
                        token.fill_(-1);enqueue_times['before_ns']=time.monotonic_ns()
                        with torch.cuda.stream(stream):
                            stream.wait_stream(main);dist.broadcast(token,src=1,group=group)
                        enqueue_times['after_ns']=time.monotonic_ns()
                    def measure():
                        before=time.monotonic_ns();begin.record(main)
                        value=kernel.apply_weights(layer,batch);end.record(main);end.synchronize()
                        return value,dict(GPU_ms=begin.elapsed_time(end),wall_ms=(time.monotonic_ns()-before)/1e6)
                    torch.cuda.nvtx.range_push(name)
                    try:value,timing=run_condition(mode,enqueue,stream.synchronize,measure)
                    finally:torch.cuda.nvtx.range_pop()
                    producer=receive(pipe);assert (producer['action'],producer['case'])==('done',case)
                    if mode!='standalone' and token.cpu().tolist()!=[case+100]*6:raise ValueError('Broadcast token bytes differ')
                    actual=value.cpu();same=torch.equal(baseline,actual)
                    row=dict(case=case,batch=count,repeat=repeat,mode=mode,nvtx=name,**timing,enqueue=enqueue_times,
                        producer=producer,native_output_identical=bool(same),native_output_sha256=hashlib.sha256(actual.view(torch.uint8).numpy().tobytes()).hexdigest())
                    with (folder/'cases.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
                    cases.append(row)
                    if repeat==0:saved[f'M{count}.{mode}']=actual
                    if not same:raise ValueError('Unchanged native fixed-geometry output differs with communication')
            del batch
        pipe.send(dict(action='stop'));save_file(saved,folder/'outputs.safetensors')
        (folder/'receiver.json').write_text(json.dumps(dict(completed=True,cases=len(cases),native_only=True,
            model_quality_qualified=False,useful_32K_MFU_qualified=False,max_reserved_GiB=torch.cuda.max_memory_reserved()/2**30),indent=2)+'\n')


def worker(spec):
    import multiprocessing as mp
    if os.environ.get('CUDA_VISIBLE_DEVICES')!=','.join(spec['operation_gpu_uuids']):raise ValueError('Require exactly two declared operation GPUs')
    assert all(sha(Path('/code')/name)==digest for name,digest in spec['bundle_sha256'].items())
    Path('/work/results').mkdir();context=mp.get_context('spawn');left,right=context.Pipe();processes=[]
    try:
        for rank,pipe in enumerate((left,right)):
            process=context.Process(target=role,args=(rank,spec,pipe));process.start();processes.append(process)
        left.close();right.close()
        deadline=time.monotonic()+240
        for p in processes:p.join(timeout=max(0.,deadline-time.monotonic()))
        if any(p.is_alive() or p.exitcode!=0 for p in processes):raise RuntimeError('Causal worker failed or exceeded its finite join')
    finally:
        for p in processes:
            if p.is_alive():p.terminate()
        for p in processes:p.join(timeout=5)


def command(spec):
    # Docker parses --gpus as CSV; quote the complete device field as one CSV item.
    value='"device='+','.join(spec['operation_gpu_uuids'])+'"'
    cmd=['docker','run','--rm','--name',spec['container'],'--network','none','--gpus',value,
        '--cpus','4','--memory','12g','--memory-swap','12g','--shm-size','1g','--pids-limit','512',
        '--cpuset-cpus',','.join(map(str,sorted(os.sched_getaffinity(0)))),'--workdir','/work']
    for source,target in ((spec['bundle'],'/code'),(spec['model'],'/model'),(spec['inputs'],'/inputs'),(spec['nsys_root'],'/nsys')):
        cmd+=['--mount','type=bind,src='+source+',dst='+target+',readonly']
    cmd+=['--mount','type=bind,src='+spec['work']+',dst=/work']
    env=dict(CUDA_VISIBLE_DEVICES=','.join(spec['operation_gpu_uuids']),PYTHONPATH='/code',PYTHONDONTWRITEBYTECODE='1',
        OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',MAX_JOBS='1',VLLM_MARLIN_USE_ATOMIC_ADD='0',
        HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',XDG_CACHE_HOME='/work/cache',VLLM_CACHE_ROOT='/work/cache/vllm',
        TRITON_CACHE_DIR='/work/cache/triton',CUDA_CACHE_PATH='/work/cache/cuda',VLLM_LOGGING_LEVEL='WARNING')
    for k,v in env.items():cmd+=['--env',k+'='+v]
    return cmd+['--entrypoint','/nsys/bin/nsys',IMAGE,'profile','--trace=cuda,nvtx,nccl,osrt','--sample=none','--cpuctxsw=none',
        '--trace-fork-before-exec=true','--cuda-graph-trace=node','--wait=all','--kill=none','--export=sqlite','--output=/work/causal',
        '/usr/bin/python3','-B','/code/'+Path(__file__).name,'--worker','--spec','/work/spec.json']


def launch(spec,output):
    from gpu_queue import UUIDS
    if os.environ.get('CUDA_VISIBLE_DEVICES')!=','.join(UUIDS) or spec['operation_gpu_uuids']!=[UUIDS[0],UUIDS[5]]:
        raise ValueError('Require the exclusive canonical six-card lease and only physical0/5 for this calibration')
    assert all(sha(p)==v for p,v in spec['source_sha256'].items())
    assert all(sha(Path(spec['bundle'])/name)==digest for name,digest in spec['bundle_sha256'].items())
    assert sha(Path(spec['nsys_root'])/'bin/nsys')==spec['nsys_launcher_sha256']
    work=Path(spec['work']);assert work.is_relative_to('/alex/gemma_swe_artifacts');work.mkdir(exist_ok=False)
    output.mkdir(parents=True,exist_ok=True);(work/'spec.json').write_text(json.dumps(spec,indent=2)+'\n');cmd=command(spec)
    (output/'launch.json').write_text(json.dumps(dict(command=cmd,spec=spec),indent=2)+'\n')
    def stop(*a):raise KeyboardInterrupt('Causal calibration stopped by its queue')
    previous=signal.signal(signal.SIGTERM,stop)
    try:
        with (output/'operation.log').open('x') as log:subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=360)
        assert json.loads((work/'results/receiver.json').read_text())['completed'] and json.loads((work/'results/producer.json').read_text())['completed']
        assert (work/'causal.sqlite').is_file() and (work/'causal.nsys-rep').is_file()
        assert sum(p.stat().st_size for p in work.glob('causal.*'))<=512*1024**2
        (output/'completion.json').write_text(json.dumps(dict(completed=True,work=str(work),causal_effect_qualified=False,
            model_quality_qualified=False,useful_MFU_qualified=False,scope=spec['scope']),indent=2)+'\n')
    finally:
        subprocess.run(['docker','rm','-f',spec['container']],capture_output=True,timeout=20);signal.signal(signal.SIGTERM,previous)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--worker',action='store_true');parser.add_argument('--spec',type=Path,required=True);parser.add_argument('--output',type=Path)
    args=parser.parse_args();spec=json.loads(args.spec.read_text());worker(spec) if args.worker else launch(spec,args.output)
