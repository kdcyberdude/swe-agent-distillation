"""Actual frozen weights/represented inputs: BF16/F32 gates and exact-shape costs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import time

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
FIXTURE = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/small-sft62-actual-local33-capture-20261019-v3/worker/native/rank0.rms34.safetensors'


def metrics(torch,value,reference,gradient=False):
    v,r = value.detach().double().reshape(-1),reference.detach().double().reshape(-1)
    error = (v-r).abs();peak = float(r.abs().max());l2 = float(r.square().sum())
    relative = float(error.square().sum())**.5/max(l2**.5,1e-300)
    maximum = float(error.max())/max(peak,1e-300)
    significant = r.abs()>=peak*.01
    return dict(finite=bool(torch.isfinite(v).all()),relative_L2=relative,max_error_over_reference_peak=maximum,
        sampled_error_over_peak_quantiles=(torch.quantile(error[::max(1,error.numel()//1024)],
            torch.tensor([.5,.95,.99,1.],device=error.device,dtype=error.dtype))/max(peak,1e-300)).tolist(),
        significant_coordinates=int(significant.sum()),
        significant_errors_above20pct=int((error[significant]>r[significant].abs()*.20).sum()),
        passed=bool(torch.isfinite(v).all()) and relative<=(.02 if gradient else .01) and maximum<=(.20 if gradient else .10))


def weights(layer):
    from safetensors import safe_open
    keys=[f'model.language_model.layers.{layer}.mlp.{name}_proj.weight' for name in ('gate','up')]
    found={}
    for path in sorted((ROOT/'models/gemma-4-E2B-it').glob('*.safetensors')):
        with safe_open(path,framework='pt',device='cpu') as file:
            for key in keys:
                if key in file.keys():found[key]=file.get_tensor(key)
    if set(found)!=set(keys):raise ValueError('Actual original frozen BF16 checkpoint matrices required')
    return tuple(found[key] for key in keys)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--CPU-job',type=Path,required=True)
    p.add_argument('--fixture',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    read=lambda p:json.loads(p.read_text())
    if read(a.CPU_job/'receipt.json').get('exit_code')!=0 or not read(a.CPU_job/'worker/result.json')['passed']:
        raise ValueError('Actual paired CPU proof required')
    for name,digest in read(a.CPU_job/'job.json')['source_sha256'].items():
        if hashlib.sha256(Path(name).read_bytes()).hexdigest()!=digest:raise ValueError('CPU source changed: '+name)
    from gpu_queue import UUIDS
    if os.environ.get('CUDA_VISIBLE_DEVICES','').split(',')!=list(UUIDS):raise ValueError('Exact exclusive GPUs0-5; noGPU6')
    import sys
    sys.path.insert(0,str(HERE/'research'))
    import pm_sft_pcie_controller_v1 as leases
    descriptors=leases.inherited_leases(leases.LAB,list(UUIDS))
    import torch
    from safetensors.torch import load_file
    from small_sft62_pair_products import pair
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
    if hashlib.sha256(a.fixture.read_bytes()).hexdigest()!=read(a.CPU_job/'worker/result.json')['fixture_sha256']:raise ValueError('Retained represented-input fixture changed')
    cpu=load_file(str(a.fixture));sample=cpu['pre_feedforward_layernorm.Y']
    if sample.shape!=(1,1024,1536) or sample.dtype!=torch.bfloat16:raise ValueError('Actual retained native preMLP norm output required')
    report=dict(passed=False,torch=torch.__version__,preferred_BLAS=str(torch.backends.cuda.preferred_blas_library()),BF16_reduced_precision_reduction=False,TF32=False,scope='Component only. Two original full frozen gate/up products, same represented BF16 inputs andincoming gradients. Actual weights and retained native1024rows; performance uses those rows tiled to original MLP chunk geometries. No whole-model, usefulMFU, communication, sustained or quality claim.',devices=[])
    for device in (0,2):
        torch.cuda.set_device(device)
        if str(torch.cuda.get_device_properties(device).uuid).lower().removeprefix('gpu-')!=UUIDS[device].lower().removeprefix('gpu-'):
            raise ValueError('Original UUID mapping required')
        torch.cuda.set_per_process_memory_fraction(12*2**30/torch.cuda.get_device_properties(device).total_memory,device)
        cases=[];numerical=[]
        device_report=dict(device=device,capability=torch.cuda.get_device_capability(device),numerical=numerical,cases=cases)
        report['devices'].append(device_report)
        for width,layer in ((6144,0),(12288,34)):
            original_weights=weights(layer)
            expected=read(a.CPU_job/'worker/result.json')['matrix_sha256'][str(layer)]
            for value,digest in zip(original_weights,expected):
                if hashlib.sha256(value.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()!=digest:raise ValueError('Actual checkpoint matrix changed')
            wg,wu=[v.to('cuda') for v in original_weights]
            if wg.shape!=(width,1536) or wu.shape!=wg.shape or wg.dtype!=torch.bfloat16:raise ValueError('Original frozen matrix identity required')
            packed=torch.stack((wg,wu));x=sample.to('cuda')
            generator=torch.Generator(device=x.device).manual_seed(760+width)
            incoming=tuple(torch.randn(1,1024,width,generator=generator,device=x.device,dtype=torch.bfloat16)*.01 for _ in range(2))
            fp=x.float().requires_grad_();oracle=tuple(torch.nn.functional.linear(fp,w.float()) for w in (wg,wu))
            dx_ref=torch.autograd.grad(oracle,fp,tuple(g.float() for g in incoming))[0]
            for name,fn in [('native',lambda v:(torch.nn.functional.linear(v,wg),torch.nn.functional.linear(v,wu))),('candidate',lambda v:pair(torch,v,packed))]:
                leaf=x.detach().requires_grad_();actual=fn(leaf)
                dx=torch.autograd.grad(actual,leaf,incoming)[0]
                checks=[metrics(torch,v,r) for v,r in zip(actual,oracle)]+[metrics(torch,dx,dx_ref,True)]
                numerical.append(dict(width=width,mode=name,checks=checks))
                (a.output/'result.json').write_text(json.dumps(report,indent=2)+'\n')
                if not all(row['passed'] for row in checks):raise ValueError('Original BF16/F32 numerical tolerance failed')
                del actual,dx,leaf
            del oracle,fp,dx_ref,incoming
            shapes=[(16384,15 if width==6144 else 20),(15756,15 if width==6144 else 20),(12288,15 if width==6144 else 20)] if device==0 else ([(2048,135),(1492,15)] if width==6144 else [(8192,40),(3540,20)])
            for rows,count in shapes:
                full=x.repeat(1,(rows+1023)//1024,1)[:,:rows].contiguous()
                functions=[('before',lambda: (torch.nn.functional.linear(full,wg),torch.nn.functional.linear(full,wu))),('candidate',lambda:pair(torch,full,packed)),('after',lambda:(torch.nn.functional.linear(full,wg),torch.nn.functional.linear(full,wu)))]
                timing={}
                for name,fn in functions:
                    for _ in range(3):value=fn();del value
                    torch.cuda.synchronize();event=[];wall=[]
                    for _ in range(7):
                        begin,end=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
                        start=time.monotonic();begin.record()
                        for _ in range(4):value=fn();del value
                        end.record();end.synchronize();event.append(begin.elapsed_time(end)/4000);wall.append((time.monotonic()-start)/4)
                    timing[name]=dict(event_seconds=event,wall_seconds=wall)
                cases.append(dict(width=width,rows=rows,forward_calls_per_update=count,timing=timing))
                (a.output/'result.json').write_text(json.dumps(report,indent=2)+'\n')
                del full
            del wg,wu,packed,x
        stats=torch.cuda.memory_stats(device)
        if stats['num_alloc_retries'] or stats['num_ooms'] or stats['reserved_bytes.all.peak']>12*2**30:raise ValueError('Original12GiB component cap/noOOM required')
        weighted={}
        for clock in ('event','wall'):
            for method,reduce in [('mean',statistics.mean),('median',statistics.median)]:
                totals={name:sum(c['forward_calls_per_update']*reduce(c['timing'][name][clock+'_seconds']) for c in cases) for name in ('before','candidate','after')}
                gain=min(totals['before'],totals['after'])-totals['candidate'];drift=abs(totals['before']-totals['after'])
                weighted[clock+'_'+method]=dict(totals=totals,saving_seconds=gain,control_drift_seconds=drift,material=gain>max(.037289,drift))
        device_report.update(weighted=weighted,allocator={k:stats[k] for k in ('reserved_bytes.all.peak','num_alloc_retries','num_ooms')})
        (a.output/'result.json').write_text(json.dumps(report,indent=2)+'\n')
        torch.cuda.empty_cache()
    report.update(passed=True,eligible_for_model_screen=all(v['material'] for d in report['devices'] for v in d['weighted'].values()))
    (a.output/'result.json').write_text(json.dumps(report,indent=2)+'\n')
