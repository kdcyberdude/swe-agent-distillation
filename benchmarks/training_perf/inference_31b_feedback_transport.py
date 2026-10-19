"""Native full-grid Marlin beside two exact-schema small feedback transports."""
import argparse
import json
import os
from pathlib import Path
import time

import inference_31b_nccl_marlin_causal as base

MODES=('standalone','pending','communication_complete','cpu_pending')


def finish_cpu(works,copy_to_gpu,synchronize):
    for work in works:work.wait()
    try:copy_to_gpu()
    finally:synchronize()


def role(rank,spec,pipe):
    import torch
    import torch.distributed as dist
    from vllm.distributed.parallel_state import get_pp_group
    torch.set_num_threads(2);torch.cuda.set_device(rank);base.configure_precision()
    prop=torch.cuda.get_device_properties(rank);base.validate_device_identity(prop,spec['operation_gpu_uuids'][rank])
    torch.cuda.set_per_process_memory_fraction(8*2**30/prop.total_memory,rank)
    folder=Path('/work/results')
    (folder/f'role{rank}_identity.json').write_text(json.dumps(dict(rank=rank,pid=os.getpid(),UUID=str(prop.uuid),name=prop.name,
        capability=[prop.major,prop.minor],SMs=prop.multi_processor_count))+'\n')
    with base.world(rank),torch.inference_mode():
        pp=get_pp_group();nccl=pp.make_sibling_device_group(group_desc='pp_broadcast');cpu=pp.cpu_group
        main=torch.cuda.current_stream(rank);stream=torch.cuda.Stream(device=rank)
        gpu=[torch.empty((6,1),dtype=torch.int64,device=rank),torch.empty((2,6),dtype=torch.int32,device=rank)]
        host=[torch.empty(t.shape,dtype=t.dtype,pin_memory=True) for t in gpu]
        def fill(values,case):
            values[0].fill_(case+100);values[1][0].fill_(case+200);values[1][1].fill_(case+300)
        # Prime both real transports and pinned host buffers before measurements.
        fill(gpu,0);fill(host,0);main.synchronize()
        with torch.cuda.stream(stream):
            stream.wait_stream(main)
            for tensor in gpu:dist.broadcast(tensor,src=1,group=nccl)
        stream.synchronize()
        for tensor in host:dist.broadcast(tensor,src=1,group=cpu)
        if rank==1:
            records=[]
            while True:
                request=base.receive(pipe)
                if request['action']=='stop':break
                case=request['case'];mode=request['mode'];assert mode in MODES
                fill(gpu,case);main.synchronize();began=time.monotonic_ns()
                pipe.send(dict(action='armed',case=case))
                if mode!='standalone':time.sleep(.1)
                released=time.monotonic_ns()
                if mode=='cpu_pending':
                    for destination,source in zip(host,gpu,strict=True):destination.copy_(source)
                    for tensor in host:dist.broadcast(tensor,src=1,group=cpu)
                elif mode!='standalone':
                    with torch.cuda.stream(stream):
                        stream.wait_stream(main)
                        for tensor in gpu:dist.broadcast(tensor,src=1,group=nccl)
                    stream.synchronize()
                record=dict(action='done',case=case,mode=mode,delay_start_ns=began,producer_release_ns=released,completed_ns=time.monotonic_ns())
                records.append(record);pipe.send(record)
            (folder/'producer.json').write_text(json.dumps(dict(completed=True,cases=records),indent=2)+'\n');return
        from safetensors import safe_open
        from safetensors.torch import save_file
        from vllm.model_executor.kernels.linear.mixed_precision.marlin import MarlinLinearKernel
        from vllm.model_executor.layers.quantization.utils.marlin_utils import USE_FP32_REDUCE_DEFAULT
        from vllm import envs
        assert USE_FP32_REDUCE_DEFAULT and not envs.VLLM_MARLIN_USE_ATOMIC_ADD
        model=Path('/model');source=Path('/inputs/layer15.pt')
        assert base.sha(model/'config.json')==spec['model_config_sha256'] and base.sha(source)==spec['input_sha256']
        assert [dict(name=p.name,bytes=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns) for p in sorted(model.glob('*.safetensors'))]==spec['weights']
        x=torch.load(source,weights_only=True,map_location='cpu')['x'];assert x.shape==(1,21504) and x.dtype==torch.bfloat16
        with safe_open(model/'model.safetensors',framework='pt',device='cpu') as file:
            packed,scales=[file.get_tensor('model.language_model.layers.15.mlp.down_proj'+suffix) for suffix in ('.weight_packed','.weight_scale')]
        kernel,layer=base.prepared_kernel(MarlinLinearKernel,packed,scales);del packed,scales
        flush=torch.empty(256*1024**2,dtype=torch.uint8,device=rank);cases=[]
        for count in (1,1024):
            batch=x.to(rank).repeat(count,1);control=kernel.apply_weights(layer,batch).cpu()
            assert torch.isfinite(control).all() and torch.equal(control,kernel.apply_weights(layer,batch).cpu())
            save_file(dict(output=control),folder/f'M{count}.control.safetensors')
            for repeat in range(3):
                for mode in MODES[repeat:]+MODES[:repeat]:
                    case=len(cases);flush.fill_(repeat)
                    for tensor in gpu:tensor.fill_(-1)
                    main.synchronize();pipe.send(dict(action='trial',case=case,mode=mode));armed=base.receive(pipe)
                    assert armed==dict(action='armed',case=case)
                    works=[];enqueue_times={};pending_at_start=None
                    def enqueue():
                        enqueue_times['before_ns']=time.monotonic_ns()
                        if mode=='cpu_pending':
                            for tensor in host:works.append(dist.broadcast(tensor,src=1,group=cpu,async_op=True))
                        else:
                            with torch.cuda.stream(stream):
                                stream.wait_stream(main)
                                for tensor in gpu:dist.broadcast(tensor,src=1,group=nccl)
                        enqueue_times['after_ns']=time.monotonic_ns()
                    def drain():
                        if mode=='cpu_pending':
                            def copy():
                                with torch.cuda.stream(stream):
                                    stream.wait_stream(main)
                                    for destination,origin in zip(gpu,host,strict=True):destination.copy_(origin,non_blocking=True)
                            finish_cpu(works,copy,stream.synchronize)
                        else:stream.synchronize()
                    begin,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                    def measure():
                        nonlocal pending_at_start
                        if mode=='cpu_pending':pending_at_start=[not work.is_completed() for work in works]
                        before=time.monotonic_ns();begin.record(main);value=kernel.apply_weights(layer,batch)
                        end.record(main);end.synchronize()
                        return value,dict(GPU_ms=begin.elapsed_time(end),wall_ms=(time.monotonic_ns()-before)/1e6)
                    name=f'gemma31b_feedback_case{case}_M{count}_{mode}';torch.cuda.nvtx.range_push(name)
                    try:value,timing=base.run_condition('pending' if mode=='cpu_pending' else mode,enqueue,drain,measure)
                    finally:torch.cuda.nvtx.range_pop()
                    producer=base.receive(pipe);assert producer['case']==case and producer['action']=='done'
                    payload=[tensor.cpu().tolist() for tensor in gpu]
                    if mode!='standalone':
                        assert payload==[[[case+100]]*6,[[case+200]*6,[case+300]*6]]
                    actual=value.cpu();same=bool(torch.equal(control,actual));save_file(dict(output=actual),folder/f'case{case:02d}.safetensors')
                    row=dict(case=case,batch=count,repeat=repeat,mode=mode,nvtx=name,**timing,enqueue=enqueue_times,
                        producer=producer,pending_CPU_work_at_compute_start=pending_at_start,received_GPU_payload=payload,native_output_identical=same)
                    with (folder/'cases.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
                    cases.append(row)
                    if not same:raise ValueError('Original full-grid native Marlin output differs across feedback transport')
        pipe.send(dict(action='stop'))
        (folder/'receiver.json').write_text(json.dumps(dict(completed=True,cases=len(cases),native_full_grid=True,
            model_quality_qualified=False,useful_32K_MFU_qualified=False),indent=2)+'\n')


base_command=base.command


def command(spec):
    value=base_command(spec);value[value.index('/code/inference_31b_nccl_marlin_causal.py')]='/code/'+Path(__file__).name
    return value


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--worker',action='store_true')
    parser.add_argument('--spec',type=Path,required=True);parser.add_argument('--output',type=Path)
    args=parser.parse_args();spec=json.loads(args.spec.read_text())
    if args.worker:base.role=role;base.worker(spec)
    else:base.command=command;base.launch(spec,args.output)
