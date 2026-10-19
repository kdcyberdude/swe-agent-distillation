"""Retained BF16/FP64 norm checks and warmed D1536 forward/backward brackets."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import statistics
import time

HERE=Path(__file__).resolve().parent


def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture',type=Path,required=True)
    parser.add_argument('--build',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();signal.alarm(110)
    visible=os.environ.get('CUDA_VISIBLE_DEVICES','').split(',')
    if len(visible)==6:
        from gpu_queue import UUIDS
        assert visible==[UUIDS[i] for i in range(6)]
        visible=[visible[2]];os.environ['CUDA_VISIBLE_DEVICES']=visible[0]
    assert len(visible)==1 and visible[0].startswith('GPU-')
    info=json.loads((args.capture/'metadata.json').read_text())['1536-1']
    operands=args.capture/'1536-1.safetensors'
    assert info['completed'] and info['dimension']==1536 and info['with_scale'] and info['eps']==1e-6
    assert hashlib.sha256(operands.read_bytes()).hexdigest()==info['sha256']
    build=json.loads((args.build/'result.json').read_text())
    assert build['passed'] and build['tests']==13 and build['offline']['eligible_for_GPU']
    args.output.mkdir(parents=True,exist_ok=False)
    import torch
    from safetensors.torch import load_file
    import small_sft_rmsnorm_warp_rows as candidate
    torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(12*2**30/torch.cuda.get_device_properties(0).total_memory)
    arch=torch.cuda.get_device_capability()[0]*10+torch.cuda.get_device_capability()[1]
    assert arch==89
    original_kernels=candidate.current.kernels
    row=candidate.row_module();row_kernels=row.kernels
    candidate.row_module=lambda:row
    compiled_rows={}
    class Track:
        def __init__(self,kernel,kind,direction):self.kernel,self.kind,self.direction=kernel,kind,direction
        def __getitem__(self,grid):
            launch=self.kernel[grid]
            def execute(*values,**kwargs):
                compiled=launch(*values,**kwargs)
                tokens=values[6 if self.direction=='forward' else 7]
                key=self.kind+'-'+self.direction+'-'+str(tokens)
                if key not in compiled_rows:
                    digest=hashlib.sha256(compiled.asm['cubin']).hexdigest()
                    compiled_rows[key]=dict(kind=self.kind,direction=self.direction,tokens=tokens,cubin_sha256=digest)
                    if tokens==32212:
                        expected=next(r for r in build['offline']['rows'] if
                            r['arch']==arch and r['kind']==self.kind and r['direction']==self.direction)
                        assert digest==expected['cubin_sha256'],'Actual JIT differs from inspected offline binary'
                    for ext in ('ptx','cubin'):
                        data=compiled.asm[ext];path=args.output/(key+'.'+ext)
                        path.write_bytes(data) if isinstance(data,bytes) else path.write_text(data)
                return compiled
            return execute
    candidate.current.kernels=lambda:tuple(Track(k,'one_row',d) for k,d in zip(original_kernels(),('forward','backward')))
    row.kernels=lambda:tuple(Track(k,'warp_rows',d) for k,d in zip(row_kernels(),('forward','backward')))
    current=candidate.current.create(torch,enabled=True);changed=candidate.create(torch,enabled=True)
    policy=load(HERE/'research/small_sft20_norm_probe.py','norm_policy')
    reporter=load(HERE/'research/sft_mfu_20261013/attention_probe.py','norm_metrics')
    reporter.POLICY.update(policy.POLICY)
    cpu=load_file(str(operands));x,g,w=[cpu[k].to('cuda') for k in ('inputs','incoming','weight')]
    def native(inputs,weight,eps):
        v=inputs.float();return (v*(v.square().mean(-1,keepdim=True)+eps).pow(-.5)*weight.float()).bfloat16()
    def execute(fn,inputs,gradient,weight):
        leaf=inputs.detach().requires_grad_();y=fn(leaf,weight,1e-6)
        dx=torch.autograd.grad(y,leaf,gradient)[0]
        return dict(Y=y.detach().reshape(1,-1,1,1536),dX=dx.detach().reshape(1,1,-1,1536))
    xx=x.double().requires_grad_();yy=xx*(xx.square().mean(-1,keepdim=True)+1e-6).pow(-.5)*w.double()
    oracle=dict(Y=yy.detach().reshape(1,-1,1,1536),dX=torch.autograd.grad(yy,xx,g.double())[0].reshape(1,1,-1,1536))
    comparisons={};results={}
    for label,fn in [('native',native),('current',current),('candidate',changed)]:
        result=execute(fn,x,g,w);results[label]=result
        comparisons[label+'_vs_FP64']={key:reporter.metrics(torch,result[key],oracle[key],key) for key in oracle}
    comparisons['candidate_vs_current']={key:reporter.metrics(torch,results['candidate'][key],results['current'][key],key) for key in oracle}
    captured=cpu['output'].to('cuda').reshape_as(results['native']['Y'])
    comparisons['native_vs_captured']=dict(Y=reporter.metrics(torch,results['native']['Y'],captured,'Y'))
    repeat=execute(changed,x,g,w)
    assert all(torch.equal(repeat[k].view(torch.uint8),results['candidate'][k].view(torch.uint8)) for k in repeat)
    report=dict(policy=policy.POLICY,capture_sha256=info['sha256'],GPU_UUID=visible[0],capability=[8,9],
        comparisons=comparisons,repeat_bytes_equal=True,retained_reference_rows=len(info['rows']),
        scope='FP64 gates on512 actual retained rows from document start/middle/tail. Full32212 geometry cost uses repeated retained samples, not a fresh full-document numerical capture or useful-work/MFU evidence.',cases={})
    (args.output/'result.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    assert all(v['passed'] for group in comparisons.values() for v in group.values())
    del oracle,xx,yy,repeat,results
    tokens=info['shape'][1];assert tokens==32212
    tiled=x.repeat((tokens+x.shape[0]-1)//x.shape[0],1)[:tokens].contiguous().reshape(info['shape'])
    incoming=g.repeat((tokens+g.shape[0]-1)//g.shape[0],1)[:tokens].contiguous().reshape(info['shape'])
    for fn in (current,changed):
        value=execute(fn,tiled,incoming,w);del value
    torch.cuda.synchronize()
    assert all(kind+'-'+direction+'-32212' in compiled_rows for kind in ('one_row','warp_rows') for direction in ('forward','backward'))
    # Restore direct launches before timing; code/resource recording is untimed.
    candidate.current.kernels=original_kernels;row.kernels=row_kernels
    report['actual_binaries']=compiled_rows
    for label,fn in [('control_before',current),('candidate',changed),('control_after',current)]:
        leaf=tiled.detach().requires_grad_();y=fn(leaf,w,1e-6)
        torch.autograd.grad(y,leaf,incoming,retain_graph=True);torch.cuda.synchronize()
        costs={}
        for direction in ('forward','backward'):
            events=[];walls=[]
            for _ in range(7):
                begin,end=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
                torch.cuda.synchronize();started=time.monotonic();begin.record()
                for _ in range(16):
                    value=fn(leaf,w,1e-6) if direction=='forward' else torch.autograd.grad(y,leaf,incoming,retain_graph=True)[0]
                    del value
                end.record();end.synchronize()
                walls.append((time.monotonic()-started)/16);events.append(begin.elapsed_time(end)/16000)
            costs[direction]=dict(event_seconds=events,wall_seconds=walls)
        report['cases'][label]=costs;del y,leaf
        (args.output/'result.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    weighted={}
    for clock in ('event','wall'):
        for name,reduce in [('mean',statistics.mean),('median',statistics.median)]:
            control=candidate_seconds=drift=0.
            for direction,count in [('forward',348),('backward',173)]:
                a,b,c=[reduce(report['cases'][label][direction][clock+'_seconds']) for label in ('control_before','candidate','control_after')]
                control+=count*min(a,c);candidate_seconds+=count*b;drift+=count*abs(a-c)
            saving=control-candidate_seconds
            weighted[clock+'_'+name]=dict(control_seconds=control,candidate_seconds=candidate_seconds,saving_seconds=saving,
                drift_seconds=drift,passed=saving>max(.037289,drift,.01*control))
    stats=torch.cuda.memory_stats();assert stats['num_alloc_retries']==stats['num_ooms']==0
    assert stats['reserved_bytes.all.peak']<=12*2**30
    report.update(completed=True,allocator={k:stats[k] for k in ('reserved_bytes.all.peak','num_alloc_retries','num_ooms')},
        weighted=weighted,eligible_for_model_diagnostic=all(v['passed'] for v in weighted.values()),model_qualified=False)
    (args.output/'result.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(completed=True,weighted=weighted,eligible=report['eligible_for_model_diagnostic'])))


if __name__=='__main__':main()
