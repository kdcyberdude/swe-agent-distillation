"""CPU-only tiny calculus/tiling/residual proof; no GPU kernel or retained payload."""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent


def run(output):
    start=time.monotonic(); assert len(os.sched_getaffinity(0))==2
    import torch
    torch.set_num_threads(2); torch.set_num_interop_threads(1)
    assert not torch.cuda.is_initialized()
    checks=[]; numerical=[]
    def check(value,name):
        assert bool(value),name; checks.append(name)
    def pieces(x):
        a=x.to(torch.bfloat16).float(); b=(x-a).to(torch.bfloat16).float(); c=(x-a-b).to(torch.bfloat16).float()
        return a,b,c
    def contraction(a,b):
        hi,mid,lo=pieces(a); return (lo@b + mid@b) + hi@b
    def exact(q,k,v,g):
        mask=torch.arange(len(k))[None,:]>torch.arange(q.shape[-2])[:,None]
        s=q.double()@k.double().T; s.masked_fill_(mask,float('-inf')); p=s.softmax(-1)
        dp=g.double()@v.double().T; ds=p*(dp-(p*dp).sum(-1,keepdim=True))
        return ds@k.double(),ds.transpose(-2,-1)@q.double(),p.transpose(-2,-1)@g.double()
    def emulate(q,k,v,g):
        t=q.shape[1]; centered=v.float()-v[0].float(); c=pieces(centered)
        score=q.float()@k.float().T
        h=(g.float()@c[2].T+g.float()@c[1].T)+g.float()@c[0].T
        m=torch.full((8,t),float('-inf')); den=torch.zeros((8,t)); num=torch.zeros((8,t))
        for first in range(0,t,32):
            last=min(first+32,t); rows=torch.arange(first,last)
            for left in range(0,last,32):
                right=min(left+32,t); allowed=torch.arange(left,right)[None,:]<=rows[:,None]
                ss=score[:,first:last,left:right].masked_fill(~allowed,float('-inf'))
                current=torch.maximum(m[:,first:last],ss.max(-1).values); alpha=(m[:,first:last]-current).exp()
                weights=(ss-current[:,:,None]).exp().masked_fill(~allowed,0.)
                den[:,first:last]=den[:,first:last]*alpha+weights.sum(-1)
                num[:,first:last]=num[:,first:last]*alpha+(weights*h[:,first:last,left:right]).sum(-1)
                m[:,first:last]=current
        delta=num/den; qgrad=torch.zeros_like(q,dtype=torch.float32)
        parts_k=[]; parts_v=[]
        for first in range(0,t,32):
            last=min(first+32,t); rows=torch.arange(first,last)
            pk=torch.zeros_like(q,dtype=torch.float32); pv=torch.zeros_like(q,dtype=torch.float32)
            for left in range(0,last,32):
                right=min(left+32,t); allowed=torch.arange(left,right)[None,:]<=rows[:,None]
                p=((score[:,first:last,left:right]-m[:,first:last,None]).exp()/den[:,first:last,None]).masked_fill(~allowed,0.)
                ds=p*(h[:,first:last,left:right]-delta[:,first:last,None])
                qgrad[:,first:last]+=contraction(ds,k[left:right].float())
                pk[:,left:right]=contraction(ds.transpose(-2,-1),q[:,first:last].float())
                pv[:,left:right]=contraction(p.transpose(-2,-1),g[:,first:last].float())
            parts_k.append(pk); parts_v.append(pv)
        summed=[]
        for private in (parts_k,parts_v):
            perhead=torch.zeros_like(q,dtype=torch.float32)
            for partial in private: perhead.add_(partial)
            shared=torch.zeros_like(k,dtype=torch.float32)
            for first in (4,0):
                gang=torch.zeros_like(shared)
                for head in range(first,first+4): gang.add_(perhead[head])
                shared.add_(gang)
            summed.append(shared.to(torch.bfloat16))
        return qgrad.to(torch.bfloat16),*summed,delta,den
    from sft31_sdpa_fp64_reference_v1 import rounding
    import numpy as np
    def gates(reference,actual):
        r=reference.numpy(); a=actual.float().numpy().astype(np.float64); _,_,ulp=rounding(r)
        rms=float(np.sqrt(np.mean(r*r))); budget=1.5*ulp+1e-6*rms
        rr=np.sqrt(np.mean(r*r,axis=-1)); er=np.sqrt(np.mean((a-r)**2,axis=-1))
        return {'element_violations':int((np.abs(a-r)>budget).sum()),'row_violations':int((er>.0045*rr).sum()),
            'max_absolute_error':float(np.max(np.abs(a-r))),'original_fixed_policy':True}
    torch.manual_seed(42)
    for t,d in ((1,64),(5,512),(33,64),(67,64)):
        q=(torch.randn(8,t,d)*.05).to(torch.bfloat16); k=(torch.randn(t,d)*.05).to(torch.bfloat16)
        v=(torch.randn(t,d)*.2).to(torch.bfloat16); g=(torch.randn(8,t,d)*.03).to(torch.bfloat16)
        out=emulate(q,k,v,g); reference=exact(q,k,v,g)
        refs=(reference[0],reference[1].sum(0),reference[2].sum(0))
        check(bool((out[0][:,0]==0).all()) and bool((out[3][:,0]==0).all()) and bool((out[4][:,0]==1).all()),f'T{t} singleton all-head semantic zero')
        check(all(x.device.type=='cpu' and torch.isfinite(x).all() for x in out),f'T{t} finite CPU-only outputs')
        for name,r,a in zip(('gQ','gK','gV'),refs,out):
            report=gates(r,a); numerical.append({'T':t,'D':d,'output':name,**report})
            check(report['element_violations']==report['row_violations']==0,f'T{t} {name} fixed-policy tiny screen')
        if t>1: check(bool((reference[1][:,0]!=0).any()),f'T{t} later queries retain key0 gradient')
        else:
            check(torch.equal(out[2].float(),g.float().sum(0).to(torch.bfloat16).float()),'Singleton shared value gradient')
        # Pivot invariance is asserted in exact normalized mathematics, not native rounded-LSE identity.
        s=q.double()@k.double().T; mask=torch.arange(t)[None,:]>torch.arange(t)[:,None]
        s.masked_fill_(mask,float('-inf')); p=s.softmax(-1); dp=g.double()@v.double().T
        h=g.double()@(v.double()-v[0].double()).T
        ds0=p*(dp-(p*dp).sum(-1,keepdim=True)); ds1=p*(h-(p*h).sum(-1,keepdim=True)/p.sum(-1,keepdim=True))
        check(torch.allclose(ds0,ds1,rtol=1e-12,atol=1e-15),f'T{t} normalized centered calculus')
    wide=torch.randn(128,64); fixed=torch.randn(64,32).to(torch.bfloat16).float()
    result=contraction(wide,fixed); ideal=wide.double()@fixed.double()
    check(bool(torch.all(torch.abs(result.double()-ideal)<1e-4)),'Three-BF16 one-wide finite CPU surrogate error')
    a,b,c=pieces(wide); check(bool(torch.all(torch.abs(a+b+c-wide)<1e-5)),'Three residual pieces reconstruct ordinary F32 values')
    kernel=HERE/'sft31_centered_tc_kernel_resume_20261008.py'; tree=ast.parse(kernel.read_text())
    calls=[n.func.attr for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)]
    check('atomic_add' not in calls and 'atomic_cas' not in calls,'No atomic gradient writes')
    check(kernel.read_text().count('tl.dot(')==7,'Source contains score, centered-three and residual-three BF16 dot sites')
    check(2*4*64*2047*512*4==2146435072,'T2047 four-head private partial workspace exact')
    for entry in ('sft31_centered_tc_operation_resume_20261008.py','sft31_centered_tc_readout_resume_20261008.py'):
        completed=subprocess.run([sys.executable,str(HERE/entry)],check=True,text=True,capture_output=True,timeout=10)
        observed=json.loads(completed.stdout); check(observed=={'dispatch_allowed':False,'Torch_imported':False,'arrays_read':False},entry+' default-off')
    import sft31_centered_tc_kernel_resume_20261008 as kernel_module
    check((kernel_module.BM.value,kernel_module.BK.value,kernel_module.FD.value,kernel_module.D.value)==(32,32,64,512),
        'Actual CPU JIT decorators import with pinned tile constants; no compilation')
    import sft31_centered_tc_readout_resume_20261008 as reader
    import tempfile
    import struct
    old_shapes=reader.expected_shapes
    reader.expected_shapes=lambda:{'tiny':('BF16',[1,4])}
    try:
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'tiny.safetensors'
            def payload(bits,dtype='BF16',shape=None,extra=b''):
                h=json.dumps({'tiny':{'dtype':dtype,'shape':shape or [1,4],'data_offsets':[0,8]}}).encode()
                path.write_bytes(struct.pack('<Q',len(h))+h+np.array(bits,dtype='<u2').tobytes()+extra)
            payload([0,0x3f80,0xbf80,1]); observed=reader.proof(path)
            check(observed['tiny']['shape']==[1,4],'Full header, BF16 finite subnormal and exact interval positive')
            for name,kwargs in (('BF16 nonfinite',{'bits':[0,0x7f80,0,0]}),
                    ('Wrong dtype',{'bits':[0]*4,'dtype':'F32'}),('Wrong shape',{'bits':[0]*4,'shape':[2,2]}),
                    ('Extra trailing byte',{'bits':[0]*4,'extra':b'x'}),('Truncated payload',{'bits':[0]*3})):
                payload(**kwargs)
                try: reader.proof(path)
                except (ValueError,AssertionError): check(True,name+' rejected')
                else: check(False,name+' accepted')
    finally: reader.expected_shapes=old_shapes
    from sft31_pivot_gq_gang_readout_resume_20261008 import fixed_metrics
    zero_ref=np.zeros((1,1,512)); zero_actual=zero_ref.copy(); zero_actual[0,0,0]=1e-12
    policy={'bf16_ulp_multiplier':1.5,'global_rms_allowance':1e-6,'row_rmse_multiplier':.0045,'global_RMS_anchor':.1}
    report=fixed_metrics(zero_ref,zero_actual,policy,[8],[0])
    check(report['element_budget_pass'] and not report['row_budget_pass'] and report['zero_reference_row_violations']==1,
        'Original zero-row rule remains zero despite positive global element floor')
    check(report['original_global_RMS_anchor']==.1 and report['subset_RMS_does_not_change_budget'],'Original cohort RMS anchor retained')
    check(set(reader.expected_shapes())==set([arm+'_'+name for arm in reader.ARMS for name in ('gQ','gK','gV')]
        +[f'gang{gang}_{name}_F32' for gang in range(2) for name in ('row_max','denominator','centered_delta')]),'Both arms/all full outputs plus scalar stats covered')
    check(not torch.cuda.is_initialized(),'No CUDA initialized')
    report={'schema':'sft31_centered_TC_CPU_proof_v1','status':'PASS','checks':checks,'check_count':len(checks),
        'numerical':numerical,'limitations':['CPU F32 matmul surrogate is not actual Triton MMA/compiler proof.',
        'Tiny numerical cases do not qualify retained T2047 gradients, GPU resources or training.',
        'Original full-group FP64 gates remain mandatory, with no policy changes.'],
        'sources':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (Path(__file__),kernel,
            HERE/'sft31_centered_tc_operation_resume_20261008.py',HERE/'sft31_centered_tc_readout_resume_20261008.py')},
        'CPU_resources':{'affinity':sorted(os.sched_getaffinity(0)),'threads':torch.get_num_threads(),'wall_seconds':time.monotonic()-start,
            'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,'CUDA_initialized':torch.cuda.is_initialized(),
            'retained_payloads_read':False,'GPU_kernel_compiled':False}}
    assert report['CPU_resources']['wall_seconds']<=120 and report['CPU_resources']['peak_RSS_bytes']<=2*2**30
    with output.open('x') as f: json.dump(report,f,indent=2,allow_nan=False); f.write('\n')
    print(json.dumps({'status':'PASS','checks':len(checks),'CPU_resources':report['CPU_resources']}))


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--output',type=Path); p.add_argument('--run',action='store_true'); a=p.parse_args()
    if not a.run: print(json.dumps({'dispatch_allowed':False,'Torch_imported':'torch' in sys.modules})); return
    assert a.output and not a.output.exists(); run(a.output)


if __name__=='__main__': main()
