"""Qualify instrumented Mirage FP8 using unchanged native operation controls."""
import argparse
import json
import os
from pathlib import Path
import uuid

import inference_mirage_fp8_probe as base
from inference_mirage_probe import run_container


def child(spec,output):
    import torch
    import inference_mirage_fp8_graph as graph_module
    from vllm.model_executor.layers.quantization.utils import fp8_utils as utils
    original_load=graph_module.load;states=[]
    class CountedKernel:
        def __init__(self,directory,record):
            if not record.get('audit'):raise ValueError('Use the instrumented export')
            self.kernel=original_load(directory,record);self.record=record;self.device=torch.cuda.current_device()
            self.hits=torch.zeros(1,device=self.device,dtype=torch.int64)
            self.last_a=torch.empty((record['m'],record['k']),device=self.device,dtype=torch.float8_e4m3fn)
            self.last_scale=torch.empty((record['m'],record['k']//128),device=self.device,dtype=torch.float32)
            states.append(self)
        def __getitem__(self,grid):
            def launch(out,a,w,sa,sb,**options):
                self.arguments=(a,w,sa,sb);self.grid=grid;self.options=options
                return self.kernel[grid](out,a,w,sa,sb,self.hits,self.last_a,self.last_scale,**options)
            return launch
    graph_module.load=CountedKernel
    try:base.child(spec,output)
    finally:graph_module.load=original_load
    completed=output/'completion.json';completed.rename(output/'operation_completion.json')
    audits=[]
    for state in states:
        torch.cuda.set_device(state.device)
        a,w,sa,sb=state.arguments;static=a.clone();out=torch.empty((a.shape[0],w.shape[0]),device=a.device,dtype=torch.bfloat16)
        captured=torch.cuda.CUDAGraph()
        with torch.cuda.graph(captured,stream=torch.cuda.Stream(device=state.device)):
            state.kernel[state.grid](out,static,w,sa,sb,state.hits,state.last_a,state.last_scale,**state.options)
        torch.cuda.synchronize();before=int(state.hits.item())
        static.copy_((-a.float()).to(a.dtype));captured.replay();torch.cuda.synchronize()
        delta=int(state.hits.item())-before
        native=utils.w8a8_triton_block_scaled_mm(static,w,sa,
            sb[::state.record['scale_repeats']].contiguous(),[128,128],torch.bfloat16)
        matched=bool(torch.equal(out,native))
        snapshots=(torch.equal(state.last_a.view(torch.uint8),static.view(torch.uint8)) and torch.equal(state.last_scale,sa))
        if delta!=1 or not snapshots or not matched:
            raise ValueError('Actual graph replay count/snapshot/native equality failed')
        row=dict(device=state.device,m=state.record['m'],k=state.record['k'],n=state.record['n'],
            tile_n=state.record['tile_n'],hits_before=before,replay_delta=delta,fresh_snapshot=True,native_BF16_identical=matched)
        audits.append(row)
        torch.save(dict(a=state.last_a.cpu(),a_scale=state.last_scale.cpu(),native=native.cpu(),mirage=out.cpu()),
            output/f'audit_device{state.device}_m{row["m"]}_k{row["k"]}_tn{row["tile_n"]}.pt')
    (output/'device_audit.json').write_text(json.dumps(dict(passed=True,rows=audits),indent=2)+'\n')
    result=json.loads((output/'operation_completion.json').read_text())
    result.update(device_counter_snapshots_passed=True,device_audit_cases=len(audits),
        scope='Same original FP8/native input quantizer and native controls, now including fused device counters/quantized-input/FP32-scale snapshots in every timed candidate. Exact one-hit fresh CUDA graph replay and full native BF16 equality validated. Actual model activation/functional quality and20minute comparisons remain unqualified.')
    completed.write_text(json.dumps(result,indent=2)+'\n')


def parent(args,spec):
    if os.environ.get('CUDA_VISIBLE_DEVICES','').split(',')!=spec['gpu_uuids']:raise ValueError('Reserve all0–5/exclude6')
    for key in ('kernel_manifest','cpu_semantics','offline_completion'):
        if base.sha(Path(spec[key]))!=spec[key+'_sha256'] or not json.loads(Path(spec[key]).read_text())['completed']:
            raise ValueError('CPU prerequisite changed: '+key)
    for name,digest in spec['frozen_sha256'].items():
        if base.sha(Path(spec['frozen'])/name)!=digest:raise ValueError('Frozen source changed')
    args.output.mkdir(parents=True,exist_ok=False);name='adk-mirage-fp8-audit-'+uuid.uuid4().hex[:12]
    command=['docker','run','--rm','--name',name,'--gpus','"device=0,1,2,3,4,5"','--cpus','16','--memory','64g',
        '--shm-size','4g','-e','CUDA_VISIBLE_DEVICES='+','.join(spec['gpu_uuids']),'-e','OMP_NUM_THREADS=1',
        '-e','PYTHONDONTWRITEBYTECODE=1','-e','TRITON_CACHE_DIR=/out/cache']
    for source,target,readonly in [(spec['frozen'],'/probe',True),(spec['kernel_directory'],'/kernels',True),
            (spec['model'],'/model',True),(str(args.spec.resolve()),'/spec.json',True),(str(args.output.resolve()),'/out',False)]:
        command+=['--mount',f'type=bind,source={source},target={target}'+(',readonly' if readonly else '')]
    command+=['--entrypoint','/usr/bin/timeout',spec['image_id'],'--signal=TERM','--kill-after=10s','340s',
        '/usr/bin/python3','/probe/inference_mirage_fp8_audit_probe.py','--child','--spec','/spec.json','--output','/out']
    (args.output/'launch.json').write_text(json.dumps(dict(command=command,spec=spec),indent=2)+'\n');run_container(command,name)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--spec',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--child',action='store_true')
    args=parser.parse_args();spec=json.loads(args.spec.read_text());child(spec,args.output) if args.child else parent(args,spec)
