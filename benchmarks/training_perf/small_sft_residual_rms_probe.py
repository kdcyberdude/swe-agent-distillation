"""Bounded synthetic D1536 component screen; no model or useful-work credit."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import time
from uuid import UUID

import small_sft_residual_rms as fused
import small_sft_rmsnorm as native


UUIDS = {0:'GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4',
         2:'GPU-ef79a5da-b848-4f9d-0757-fef2c475b445'}


def device_uuid(value):
    return 'GPU-'+str(UUID(str(value).removeprefix('GPU-')))


def screen(torch,device):
    torch.cuda.set_device(device)
    raw_uuid = str(torch.cuda.get_device_properties(device).uuid)
    print(json.dumps(dict(device=device,raw_uuid=raw_uuid)),flush=True)
    actual_uuid = device_uuid(raw_uuid)
    assert actual_uuid==UUIDS[device],(device,raw_uuid,actual_uuid,UUIDS[device])
    torch.cuda.set_per_process_memory_fraction(8*2**30/torch.cuda.get_device_properties(device).total_memory,device)
    torch.manual_seed(902+device)
    torch.cuda.reset_peak_memory_stats(device)
    norm = native.create(torch,enabled=True)
    operation = fused.create(torch,enabled=True)
    checks = []
    for case,tokens in (('full',32140 if device==0 else 32212),('zero',17),('outlier',127)):
        x = torch.randn(1,tokens,1536,device=device,dtype=torch.bfloat16)
        skip = torch.randn_like(x)
        weight = torch.randn(1536,device=device,dtype=torch.bfloat16)
        incoming = torch.randn_like(x)
        identity = torch.randn_like(x)
        if case=='zero':x.zero_();incoming.zero_();identity.zero_();skip.zero_()
        if case=='outlier':x[0,0,0]=256;incoming[0,1,1]=128;identity[0,1,2]=-128
        for post in (False,True):
            pairs = []
            for candidate in (False,True):
                a = x.detach().requires_grad_();b = skip.detach().requires_grad_()
                if post:
                    y = operation(a,weight,residual=b) if candidate else b+norm(a,weight,1e-6)
                    y.backward(incoming)
                    assert torch.equal(b.grad,incoming)
                else:
                    y,residual = operation(a,weight) if candidate else (norm(a,weight,1e-6),a)
                    assert residual.data_ptr()==a.data_ptr()
                    torch.autograd.backward((y,residual),(incoming,identity))
                pairs.append((y.detach(),a.grad))
            assert all(torch.equal(a,b) for a,b in zip(*pairs)),(device,case,post,'native BF16 boundary mismatch')
            # Independent FP64 oracle on a declared 1024-row maximum sample.
            indices = torch.linspace(0,tokens-1,min(1024,tokens),device=device).long()
            xx = x[:,indices].double();ww = weight.double();gg = incoming[:,indices].double()
            ss = xx.square().mean(-1,keepdim=True)+1e-6
            yy = (xx*ss.pow(-.5)*ww).to(torch.bfloat16)
            ds = ((gg*ww)*xx).sum(-1,keepdim=True)*(-.5)*ss.pow(-1.5)
            dx = ((gg*ww)*ss.pow(-.5)+(ds/1536*2)*xx).to(torch.bfloat16)
            if post:yy = skip[:,indices]+yy
            else:dx = dx+identity[:,indices]
            metrics = []
            for name,actual,reference,limits in [('Y',pairs[1][0][:,indices],yy,(.01,.10)),
                    ('dX',pairs[1][1][:,indices],dx,(.02,.20))]:
                actual,reference = actual.double(),reference.double()
                assert torch.isfinite(actual).all() and torch.isfinite(reference).all()
                diff = actual-reference
                relative = float(torch.linalg.vector_norm(diff)/torch.linalg.vector_norm(reference).clamp_min(1e-30))
                peak = float(diff.abs().max()/reference.abs().max().clamp_min(1e-30))
                assert relative<=limits[0] and peak<=limits[1],(device,case,post,name,relative,peak)
                metrics.append(dict(name=name,relative_L2=relative,max_error_over_reference_peak=peak))
            checks.append(dict(case=case,tokens=tokens,post=post,native_bytes_equal=True,
                reference_rows=len(indices),reference_metrics=metrics))
        del x,skip,weight,incoming,identity,pairs,xx,ww,gg,ss,yy,ds,dx

    # Full natural row counts; all tensors stay device-local.
    tokens = 32140 if device==0 else 32212
    x = torch.randn(1,tokens,1536,device=device,dtype=torch.bfloat16)
    skip = torch.randn_like(x);g = torch.randn_like(x);w = torch.randn(1536,device=device,dtype=torch.bfloat16)
    y = torch.empty_like(x);temporary = torch.empty_like(x);dx = torch.empty_like(x)
    stats = [torch.empty(tokens,device=device,dtype=torch.float32) for _ in range(2)]
    xx,h,t,d,xs = native.geometry(x);gg,_,_,_,gs = native.geometry(g)
    rr,_,_,_,rs = native.geometry(skip)
    def forward(candidate):
        if candidate:
            fused.kernels()[0][(tokens,)](xx,w,y,*stats,skip,True,h,t,d,*xs[:3],True,1e-6,2048,
                num_warps=4,enable_fp_fusion=False)
        else:
            native.kernels()[0][(tokens,)](xx,w,temporary,*stats,h,t,d,*xs[:3],True,1e-6,2048,
                num_warps=4,enable_fp_fusion=False)
            torch.add(temporary,skip,out=y)
    forward(False)
    def backward(candidate):
        if candidate:
            fused.kernels()[1][(tokens,)](gg,xx,w,*stats,dx,rr,True,*rs,h,t,d,*xs[:3],*gs,True,2048,
                num_warps=4,enable_fp_fusion=False)
        else:
            native.kernels()[1][(tokens,)](gg,xx,w,*stats,temporary,h,t,d,*xs[:3],*gs,True,2048,
                num_warps=4,enable_fp_fusion=False)
            torch.add(temporary,skip,out=dx)
    timings = {}
    for name,fn in [('post_forward',forward),('pre_backward',backward)]:
        for candidate in (False,True):
            for _ in range(5):fn(candidate)
        samples = dict(before=[],candidate=[],after=[])
        wall_samples = dict(before=[],candidate=[],after=[])
        for _ in range(9):
            for label,candidate in [('before',False),('candidate',True),('after',False)]:
                start,end = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                began = time.monotonic()
                start.record()
                for _ in range(20):fn(candidate)
                end.record();end.synchronize()
                samples[label].append(start.elapsed_time(end)/20)
                wall_samples[label].append((time.monotonic()-began)*1000/20)
        medians = {k:statistics.median(v) for k,v in samples.items()}
        timings[name] = dict(samples_ms=samples,wall_samples_ms=wall_samples,median_ms=medians,
            conservative_gain_ms=min(medians['before'],medians['after'])-medians['candidate'])
    torch.cuda.synchronize(device)
    peak = torch.cuda.max_memory_reserved(device)
    allocation = torch.cuda.memory_stats(device)
    assert peak<8*2**30 and allocation['num_ooms']==allocation['num_alloc_retries']==0
    conditional = 210*timings['post_forward']['conservative_gain_ms']+70*timings['pre_backward']['conservative_gain_ms']
    return dict(device=device,uuid=actual_uuid,raw_uuid=raw_uuid,checks=checks,timing=timings,reserved_peak_bytes=peak,
        conditional_210post_70pre_gain_ms=conditional,
        eligible_for_actual_input_screen=conditional>37.289 and all(v['conservative_gain_ms']>0 for v in timings.values()),
        scope='Synthetic represented BF16 inputs at natural row counts, plus zero/outlier cases. Native-byte equality and sampled FP64 reference; no actual activation/weight, model, quality, critical-path or MFU proof. 210post/70pre is a nominal full-update scenario; actual rematerialization and branch counts must be verified before integration. Timing includes original add and preserves BF16 stores.')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    import torch
    from gpu_queue import UUIDS as QUEUE_UUIDS
    assert os.environ.get('CUDA_VISIBLE_DEVICES','').split(',')==[QUEUE_UUIDS[i] for i in range(6)]
    root = Path(__file__).resolve().parents[2]
    receipt = root/'benchmarks/results/training_perf/gpu_queue/jobs/small-sft70-residual-rms-CPU-20261018-v2/receipt.json'
    assert json.loads(receipt.read_text())['exit_code']==0
    torch.set_num_threads(2)
    args.output.mkdir(parents=True,exist_ok=False)
    started = time.monotonic()
    rows = []
    for device in UUIDS:
        rows.append(screen(torch,device))
        torch.cuda.empty_cache()
        (args.output/f'device{device}.json').write_text(json.dumps(rows[-1],indent=2)+'\n')
    result = dict(passed=True,rows=rows,wall_seconds=time.monotonic()-started,
        source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),Path(fused.__file__),Path(native.__file__)]},
        eligible_devices=[r['device'] for r in rows if r['eligible_for_actual_input_screen']])
    (args.output/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(passed=True,eligible_devices=result['eligible_devices'],wall_seconds=result['wall_seconds'])))
