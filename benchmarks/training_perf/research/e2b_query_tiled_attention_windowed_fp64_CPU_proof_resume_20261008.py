"""Bounded CPU exact-zero/window-boundary semantics and retained-operation source proof."""
import argparse
import ast
from contextlib import redirect_stdout
import copy
import hashlib
import io
import json
import math
import os
from pathlib import Path
import resource
import signal
import sys
import time
import types
from unittest.mock import patch
import numpy as np
import e2b_query_tiled_attention_windowed_fp64_operation_resume_20261008 as w
import e2b_query_tiled_attention_windowed_fp64_readout_resume_20261008 as r

HERE=Path(__file__).resolve().parent

def run():
    began=time.monotonic();checks=[];metrics=[]
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('Windowed proof110s')))
    signal.setitimer(signal.ITIMER_REAL,110)
    assert os.sched_getaffinity(0)=={45} and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    assert all(os.environ.get(k)=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'))
    def check(name,ok):assert ok,name;checks.append({'name':name,'passed':True})
    def reject(name,fn):
        try:fn()
        except (ValueError,KeyError):check(name,True)
        else:check(name,False)
    for module in (w,r):
        out=io.StringIO()
        with patch.object(sys,'argv',[module.__file__]),redirect_stdout(out):module.main()
        check(module.__name__+' default-off no framework', 'false' in out.getvalue() and 'torch' not in sys.modules)
    source=w.source();previous=w.previous.source()
    inverse=source
    for before,after in [
        ('import e2b_query_tiled_attention_fp64_resume_20261008 as tiled','import e2b_query_tiled_attention_windowed_fp64_resume_20261008 as tiled'),
        ("'fp64_candidate'","'windowed_fp64_candidate'"),("'fp64_candidate_repeat'","'windowed_fp64_candidate_repeat'"),
        ("'e2b_query_tiled_attention_fp64_operation_v1'","'e2b_query_tiled_attention_windowed_fp64_operation_v1'"),
        ("'fp64-tiled-attention-operation.json'","'windowed-fp64-tiled-attention-operation.json'")]:
        inverse=w.replace(inverse,after,before)
    check('Original retained-input operation exact five route/metadata seams',inverse==previous)
    check('No generated fixtures or reference contraction', 'torch.randn' not in source and 'reference64.' not in source)
    old=ast.parse(w.previous.KERNEL.read_text());new=ast.parse(w.KERNEL.read_text())
    get=lambda tree,name:ast.dump(next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name),include_attributes=False)
    check('F64 tile arithmetic and BF16 output cast exactly unchanged',get(old,'_tile')==get(new,'_tile'))
    kernel=w.KERNEL.read_text()
    check('F64 outer casts/repeats precede window/checkpoint loop',
          kernel.index('query64 = query.double()')<kernel.index('for start, stop, key_start, key_stop in ranges:')
          and 'keys64[:, :, key_start:key_stop, :]' in kernel and 'attention_mask[:, :, start:stop, key_start:key_stop]' in kernel)
    check('Checkpoint/output/method contract unchanged', 'use_reentrant=False, preserve_rng_state=True' in kernel
          and 'output.register_hook(native.require_gradient_precision)' in kernel and 'return output, None' in kernel)
    # Reuse the exact original pre-framework resource admission with only worker/kernel globals.
    scope={**vars(w.original),'__file__':w.__file__,'KERNEL':w.KERNEL}
    admit=types.FunctionType(w.original.admit.__code__,scope)
    plan={'dispatch_allowed':True,'default_off':False,'worker_sha256':w.sha(w.__file__),'kernel_sha256':w.sha(w.KERNEL),
          'cases':w.CASES,'policy':w.POLICY,'physical_GPU':1,'UUID':w.UUID,
          'source_sha256':{w.__file__:w.sha(w.__file__)}}
    check('Original GPU1 resource/source/case/policy admission',admit(plan,{'CUDA_VISIBLE_DEVICES':w.UUID},{45}) is None)
    for name,changed in [('held',{'dispatch_allowed':False}),('kernel',{'kernel_sha256':'0'*64}),
                         ('GPU',{'physical_GPU':0}),('policy',{'policy':{}}),('cases',{'cases':[]})]:
        reject('Original admission rejects '+name,lambda changed=changed:admit({**plan,**changed},{'CUDA_VISIBLE_DEVICES':w.UUID},{45}))
    reject('Original admission rejects CPU oversubscription',lambda:admit(plan,{'CUDA_VISIBLE_DEVICES':w.UUID},{45,46}))
    # Original accuracy formulas are byte-identical function objects; additional ledger checks cannot waive them.
    check('Original strict summarize/array functions reused',r.summarize is r.basis.summarize and r.arrays is r.basis.arrays)
    import torch
    from transformers.models.gemma4.modeling_gemma4 import repeat_kv
    import e2b_attention_candidate_v2_integration as native
    import e2b_query_tiled_attention_windowed_fp64_resume_20261008 as c
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    flags=[(torch.backends.cuda.matmul,'allow_tf32'),(torch.backends.cudnn,'allow_tf32'),
           (torch.backends.cuda.matmul,'allow_fp16_reduced_precision_reduction'),
           (torch.backends.cuda.matmul,'allow_bf16_reduced_precision_reduction')]
    previous_flags=[getattr(o,n) for o,n in flags];calls=native._active_calls
    try:
        for o,n in flags:setattr(o,n,False)
        c._MASK_CACHE.clear()
        check('F64 exponential exact zero in declared guard domain',torch.exp(torch.tensor(-800.,dtype=torch.float64)).item()==0.)
        for tokens,dim,window in [(1,256,512),(513,256,512),(1025,256,512),(9,512,None)]:
            generator=torch.Generator().manual_seed(20261008+tokens)
            def represented(shape):return (torch.randn(shape,generator=generator)*.125).to(torch.bfloat16)
            q,k,v=[represented(s) for s in [(1,8,tokens,dim),(1,1,tokens,dim),(1,1,tokens,dim)]]
            incoming=represented((1,tokens,8,dim))
            rows=torch.arange(tokens)[:,None];cols=torch.arange(tokens)[None,:];allowed=cols<=rows
            if window is not None:allowed&=(rows-cols)<window
            mask=torch.where(allowed,0.,torch.finfo(torch.bfloat16).min).to(torch.bfloat16)[None,None]
            refs=[x.double().detach().requires_grad_() for x in (q,k,v)]
            scores=refs[0]@repeat_kv(refs[1],8).transpose(2,3)+mask.double()
            probabilities=torch.softmax(scores,dim=-1)
            check(f'T{tokens} all removed masked F64 probabilities exactly zero',
                  torch.count_nonzero(probabilities.masked_select(~allowed[None,None].expand_as(probabilities))).item()==0)
            ideal=(probabilities@repeat_kv(refs[2],8)).transpose(1,2).contiguous()
            reference=[ideal,*torch.autograd.grad(ideal,refs,grad_outputs=incoming.double())]
            del scores,probabilities,refs,ideal
            leaves=[x.detach().requires_grad_() for x in (q,k,v)];native._active_calls=[]
            y,weights=c.attention_forward(types.SimpleNamespace(num_key_value_groups=8),*leaves,mask,scaling=1.,sliding_window=window)
            output=[y,*torch.autograd.grad(y,leaves,grad_outputs=incoming)]
            case_metrics={}
            for key,actual,high in zip(('Y','gQ','gK','gV'),output,reference):
                verdict=r.summarize(high.detach().numpy(),actual.detach().view(torch.uint16).numpy())
                check(f'T{tokens} {key} unchanged strict coordinate/row/exactzero gates',verdict['coordinate_and_each_row_gates_pass'])
                case_metrics[key]=verdict
            check(f'T{tokens} original BF16 output/leaves; no probability export',weights is None and all(x.dtype==torch.bfloat16 for x in output))
            ledger=native._active_calls[0]
            data={'input.'+key:x.detach().view(torch.uint16).numpy() for key,x in zip(('Q','K','V'),(q,k,v))}
            check(f'T{tokens} actual consumed domain/key-range ledger',r.window_ledger(ledger,tokens,dim,window,data) is None)
            ranges=c.key_ranges(tokens,window)
            check(f'T{tokens} every originally allowed key survives crop',
                  all(bool(allowed[a:b,:u].any()) is False and bool(allowed[a:b,z:].any()) is False for a,b,u,z in ranges))
            check(f'T{tokens} local maximum union1023/globalfull',all(z-u<=1023 if window else u==0 and z==tokens for a,b,u,z in ranges))
            before=len(c._MASK_CACHE);again=c._verified_mask(mask,tokens,window)
            check(f'T{tokens} immutable mask identity cache bounded',again['mask_identity_cache_hit'] and len(c._MASK_CACHE)<=2 and before<=2)
            mask[0,0,0,-1]=0
            if tokens>1:
                reject(f'T{tokens} mask mutation invalidates cache/rejects removedkey unmask',lambda:c._verified_mask(mask,tokens,window))
                mask[0,0,0,-1]=torch.finfo(torch.bfloat16).min
                check(f'T{tokens} valid changed version revalidated',not c._verified_mask(mask,tokens,window)['mask_identity_cache_hit'])
            metrics.append({'tokens':tokens,'dim':dim,'window':window,'strict_metrics':case_metrics,
                            'ranges':ranges,'mask_witness':ledger['mask_witness'],'zero_weight_domain':ledger['zero_weight_domain']})
            del reference,leaves,y,output,mask,q,k,v,incoming
        check('Local query511/512 and1023/1024 boundary key unions',
              c.key_ranges(1025,512)==[[0,512,0,512],[512,1024,1,1024],[1024,1025,513,1025]])
        reject('Unsupported local window',lambda:c.key_ranges(1025,256))
        reject('Missing supplied mask',lambda:c._verified_mask(None,1,512))
        q=torch.zeros((1,8,1,256),dtype=torch.bfloat16);k=torch.zeros((1,1,1,256),dtype=torch.bfloat16);v=k.clone()
        q[0,0,0,0]=131072
        reject('Magnitude domain fails closed',lambda:c._zero_weight_domain(q,k,v))
        q.zero_();k[0,0,0,0]=float('nan')
        reject('Nonfinite Q/K fails closed',lambda:c._zero_weight_domain(q,k,v))
        k.zero_();v[0,0,0,0]=float('inf')
        reject('Nonfinite V fails closed',lambda:c._zero_weight_domain(q,k,v))
        mask=torch.zeros((1,1,1,1),dtype=torch.bfloat16)
        reject('Floating mask other precision rejected',lambda:c._verified_mask(mask.float(),1,512))
        mask[0,0,0,0]=torch.finfo(torch.bfloat16).min
        reject('All masked row rejected; diagonal required',lambda:c._verified_mask(mask,1,512))
    finally:
        c._MASK_CACHE.clear();native._active_calls=calls
        for (o,n),v in zip(flags,previous_flags):setattr(o,n,v)
    check('Original flags/ledger restored; no CUDA init',all(getattr(o,n)==v for (o,n),v in zip(flags,previous_flags))
          and native._active_calls is calls and not torch.cuda.is_initialized())
    result={'schema':'e2b_windowed_fp64_CPU_semantic_source_proof_v1','status':'PASS','checks':checks,'checks_count':len(checks),
        'worker_sha256':w.sha(w.__file__),'kernel_sha256':w.sha(w.KERNEL),'reader_sha256':r.sha(r.__file__),
        'proof_source_sha256':r.sha(__file__),'source_generated_run_sha256':hashlib.sha256(source.encode()).hexdigest(),
        'CPU_boundary_semantics':metrics,'CPU':{'wall_seconds':time.monotonic()-began,'affinity':sorted(os.sched_getaffinity(0)),
        'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,'math_threads':1,
        'GPU_HTTP_Docker_calls':0,'CUDA_initialized':False},
        'scope':'CPU represented boundary cases distinct from original stored GPU cases; exact-zero masks/domain and full ideal F64 Y/Q/K/V semantic gates. No GPU outputs, learner, performance or actual13187 numerical qualification.'}
    assert result['CPU']['wall_seconds']<110 and result['CPU']['peak_RSS_bytes']<2*2**30
    signal.setitimer(signal.ITIMER_REAL,0);return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();result=run()
    with a.output.open('x') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps({'status':result['status'],'checks':result['checks_count'],'CPU':result['CPU']}))
