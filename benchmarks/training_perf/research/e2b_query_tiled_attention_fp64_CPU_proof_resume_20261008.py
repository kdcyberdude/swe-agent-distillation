"""Tiny actual CPU F64 tiled semantics and synthetic prospective archive/resource proof."""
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
import struct
import sys
import tempfile
import textwrap
import time
import types
from unittest.mock import patch
import numpy as np
import e2b_query_tiled_attention_fp64_operation_resume_20261008 as worker
import e2b_query_tiled_attention_fp64_readout_resume_20261008 as r
from sft31_sdpa_fp64_reference_v1 import rounding

HERE=Path(__file__).resolve().parent
KERNEL_SEAMS=[
    ('"""Provisional native-FP32 query tiles; shared casts precede all checkpoints."""',
     '"""Accuracy control: complete F64 query tiles and shared accumulation before BF16 leaves."""'),
    ('query32','query64'),('keys32','keys64'),('values32','values64'),('mask.float()','mask.double()'),
    ('dtype=torch.float32','dtype=torch.float64'),('query.float()','query.double()'),
    ('key.float()','key.double()'),('value.float()','value.double()'),
    ('Current score-only E2B route; ideal native objective, unqualified rounding.',
     'Current score-only objective; expensive F64 precision control, unqualified CUDA.'),
    ("'F32_shared_casts_outside_tiles':True","'F64_shared_casts_outside_tiles':True"),
    ('One cast node each: every tile/head contribution accumulates in FP32 before BF16 leaf gradients.',
     'One cast node each: every tile/head contribution accumulates in F64 before BF16 leaf gradients.')]


def run():
    began=time.monotonic();checks=[];tiny_metrics=[]
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('F64 CPU proof110s')));signal.setitimer(signal.ITIMER_REAL,110)
    assert len(os.sched_getaffinity(0))==1 and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    assert all(os.environ.get(k)=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'))
    def check(name,ok):assert ok,name;checks.append({'name':name,'passed':True})
    def reject(name,fn):
        try:fn()
        except (ValueError,KeyError):check(name,True)
        else:check(name,False)
    def write(path,value):path.write_text(json.dumps(value,allow_nan=False)+'\n')
    def link(path):return {'path':str(path),'sha256':r.sha(path)}
    for name,module in [('worker',worker),('reader',r)]:
        stream=io.StringIO()
        with patch.object(sys,'argv',[module.__file__]),redirect_stdout(stream):module.main()
        check(name+' defaultoff before frameworks',('false' in stream.getvalue()) and 'torch' not in sys.modules)
    old=Path(worker.original.KERNEL).read_text()
    for before,after in KERNEL_SEAMS:assert before in old;old=old.replace(before,after)
    check('F64 kernel exact declared cast/dtype/ledger seams only',old==worker.KERNEL.read_text())
    tree=ast.parse(old);forward=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='attention_forward')
    loop=next(n for n in forward.body if isinstance(n,ast.For) and ast.unparse(n.target)=='start')
    check('all shared F64 cast nodes outside query checkpoints',old.index('query64 = query.double()')<old.index('for start in range')
          and 'key.double()' not in ast.unparse(loop) and 'value.double()' not in ast.unparse(loop))
    check('complete F64 score softmax AV; original BF16 output cast', 'dtype=torch.float64' in old
          and 'values64).to(output_dtype)' in old and '.float()' not in old
          and 'attention_mask[:, :, start:stop, :]' in old)
    source=worker.source();compile(source,'<new-source-proof>','exec')
    check('retained-input operation no generation or reference contraction','torch.randn' not in source
          and "stored['input.'+key].to(device='cuda')" in source and 'reference64.' not in source
          and 'leaves=[x.double()' not in source)
    check('only new candidate+repeat, preserved BF16 incoming autograd',"[('fp64_candidate',tiled.attention_forward),('fp64_candidate_repeat',tiled.attention_forward)]" in source
          and 'gradients=torch.autograd.grad(y,leaves,grad_outputs=incoming)' in source)
    scope={**vars(worker.original),'__file__':worker.__file__,'KERNEL':worker.KERNEL}
    admitted=types.FunctionType(worker.original.admit.__code__,scope)
    plan={'dispatch_allowed':True,'default_off':False,'worker_sha256':worker.sha(worker.__file__),
        'kernel_sha256':worker.sha(worker.KERNEL),'cases':worker.CASES,'policy':worker.POLICY,
        'physical_GPU':1,'UUID':worker.UUID,'source_sha256':{worker.__file__:worker.sha(worker.__file__)}}
    check('own exact preframework GPU1 operation contract',admitted(plan,{'CUDA_VISIBLE_DEVICES':worker.UUID},{45}) is None)
    for name,change in [('defaultoff',{'dispatch_allowed':False}),('foreignworker',{'worker_sha256':'0'*64}),
        ('foreignkernel',{'kernel_sha256':'0'*64}),('wrongGPU',{'physical_GPU':0}),('policy',{'policy':{}}),('cases',{'cases':[]})]:
        reject('preframework '+name,lambda change=change:admitted({**plan,**change},{'CUDA_VISIBLE_DEVICES':worker.UUID},{45}))
    reject('preframework wrong UUID',lambda:admitted(plan,{'CUDA_VISIBLE_DEVICES':'GPU-foreign'},{45}))
    reject('preframework CPU oversubscription',lambda:admitted(plan,{'CUDA_VISIBLE_DEVICES':worker.UUID},{45,46}))
    # Original complete synthetic admission/header/negative block, changing only source and runtime routes.
    proof_source=(HERE/'e2b_query_tiled_attention_readout_CPU_proof_resume_20261008.py').read_text()
    fn=next(n for n in ast.parse(proof_source).body if isinstance(n,ast.FunctionDef) and n.name=='run')
    block=next(n for n in fn.body if isinstance(n,ast.With) and 'TemporaryDirectory' in ast.unparse(n))
    code=textwrap.dedent(ast.get_source_segment(proof_source,block))
    code=code.replace("'e2b_query_tiled_attention_resume_20261008.py'","'e2b_query_tiled_attention_fp64_resume_20261008.py'")
    code=code.replace("'e2b_query_tiled_attention_operation_v1'","'e2b_query_tiled_attention_fp64_operation_v1'")
    code=code.replace("'worker/tiled-attention-operation.json'","'worker/fp64-tiled-attention-operation.json'")
    _,bits,_=rounding(np.ones((3,256),dtype=np.float64))
    exec(compile(code,__file__+':unchanged-synthetic-admission-new-route','exec'),{**globals(),**locals()})
    # Unchanged full strict metric proves finite/zero/coordinate/row semantics independently of repeatability.
    ref=np.ones((3,256));_,bits,_=rounding(ref)
    check('strict finite exact represented rows pass',r.summarize(ref,bits)['coordinate_and_each_row_gates_pass'])
    zero=np.zeros((2,256));zb=np.zeros((2,256),dtype=np.uint16);zb[0,0]=1
    check('strict exactzero row retains nonzero rejection',r.summarize(zero,zb)['nonzero_error_on_exact_zero_rows']==1)
    bad=bits.copy();bad[0]=0
    check('strict coordinate and eachrow failures retained',not r.summarize(ref,bad)['coordinate_and_each_row_gates_pass'])
    bad=bits.copy();bad[0,0]=0x7f80;reject('strict nonfinite rejection',lambda:r.summarize(ref,bad))
    import torch
    from transformers.models.gemma4 import modeling_gemma4 as model
    import e2b_attention_candidate_v2_integration as native
    import e2b_query_tiled_attention_fp64_resume_20261008 as candidate
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    check('actual Torch CPU proof before CUDA initialization',not torch.cuda.is_initialized())
    previous_tile=candidate.QUERY_TILE;previous_calls=native._active_calls;repeat=model.repeat_kv;original_tile=candidate._tile
    flags=[(torch.backends.cuda.matmul,'allow_tf32'),(torch.backends.cudnn,'allow_tf32'),
        (torch.backends.cuda.matmul,'allow_fp16_reduced_precision_reduction'),
        (torch.backends.cuda.matmul,'allow_bf16_reduced_precision_reduction')]
    previous=[getattr(owner,name) for owner,name in flags]
    try:
        for owner,name in flags:setattr(owner,name,False)
        candidate.QUERY_TILE=8
        for tokens,dim,window in [(1,256,None),(5,512,None),(17,256,3)]:
            generator=torch.Generator().manual_seed(732300+tokens+dim)
            def represented(shape):return (torch.randn(shape,generator=generator)*.125).to(torch.bfloat16)
            operands=[represented((1,8,tokens,dim)),represented((1,1,tokens,dim)),represented((1,1,tokens,dim))]
            incoming=represented((1,tokens,8,dim));rows=torch.arange(tokens)[:,None];cols=torch.arange(tokens)[None,:]
            allowed=cols<=rows
            if window is not None:allowed&=(rows-cols)<window
            mask=torch.where(allowed,0.,torch.finfo(torch.bfloat16).min).to(torch.bfloat16)[None,None]
            ref=[x.double().detach().requires_grad_() for x in operands]
            p=torch.softmax(ref[0]@repeat(ref[1],8).transpose(2,3)+mask.double(),dim=-1)
            ideal=(p@repeat(ref[2],8)).transpose(1,2).contiguous()
            reference=[ideal,*torch.autograd.grad(ideal,ref,grad_outputs=incoming.double())]
            tile_calls=[];shared=[];expanded=[]
            def tile(q,k,v,m,dtype):
                tile_calls.append((q.dtype,k.dtype,v.dtype,dtype,q.shape[2],k.shape[2]))
                return original_tile(q,k,v,m,dtype)
            def observed_repeat(value,groups):
                result=repeat(value,groups);index=len(shared);shared.append(None);expanded.append(None)
                if value.requires_grad:
                    value.register_hook(lambda grad,index=index:shared.__setitem__(index,grad.detach().clone()))
                    result.register_hook(lambda grad,index=index:expanded.__setitem__(index,grad.detach().clone()))
                return result
            outputs=[]
            with patch.object(candidate,'_tile',tile),patch.object(model,'repeat_kv',observed_repeat):
                leaves=[x.detach().requires_grad_() for x in operands];native._active_calls=[]
                y,weights=candidate.attention_forward(types.SimpleNamespace(num_key_value_groups=8),*leaves,mask,dropout=0.,scaling=1.,softcap=None)
                outputs=[y,*torch.autograd.grad(y,leaves,grad_outputs=incoming)]
                check(f'T{tokens}D{dim} full keys/F64 tile/checkpoint calls',len(tile_calls)>=math.ceil(tokens/8)
                      and all(q==k==v==torch.float64 and dtype==torch.bfloat16 and keys==tokens and qt<=8
                              for q,k,v,dtype,qt,keys in tile_calls))
                check(f'T{tokens}D{dim} actual shared/expanded gradient dtype F64',len(shared)==len(expanded)==2
                      and all(x is not None and x.dtype==torch.float64 for x in shared+expanded))
                check(f'T{tokens}D{dim} shared F64 head reduce before original BF16 leaf',all(torch.equal(s.sum(1,keepdim=True),g)
                      and torch.equal(g.to(torch.bfloat16),leaf) for s,g,leaf in zip(expanded,shared,outputs[2:])))
                check(f'T{tokens}D{dim} BF16 output and discarded weights',weights is None and all(x.dtype==torch.bfloat16 for x in outputs))
            metrics={}
            for key,actual,high in zip(('Y','gQ','gK','gV'),outputs,reference):
                metrics[key]=r.summarize(high.detach().numpy(),actual.detach().view(torch.uint16).numpy())
                check(f'T{tokens}D{dim} {key} unchanged full strict F64 gates',metrics[key]['coordinate_and_each_row_gates_pass'])
            tiny_metrics.append({'tokens':tokens,'head_dim':dim,'window':window,'metrics':metrics})
            leaves=[x.detach().requires_grad_() for x in operands]
            y,_=candidate.attention_forward(types.SimpleNamespace(num_key_value_groups=8),*leaves,mask,scaling=1.)
            again=[y,*torch.autograd.grad(y,leaves,grad_outputs=incoming)]
            check(f'T{tokens}D{dim} repeat separately observed bytes',all(torch.equal(a.view(torch.uint8),b.view(torch.uint8)) for a,b in zip(outputs,again)))
            from torch.utils.checkpoint import checkpoint
            leaves=[x.detach().requires_grad_() for x in operands]
            y=checkpoint(lambda q,k,v:candidate.attention_forward(types.SimpleNamespace(num_key_value_groups=8),q,k,v,mask,scaling=1.)[0],
                         *leaves,use_reentrant=False)
            check(f'T{tokens}D{dim} nested checkpoint finite gradients',all(torch.isfinite(g).all() for g in torch.autograd.grad(y,leaves,grad_outputs=incoming)))
        q,k,v=operands
        for name,kwargs in [('dropout',{'dropout':.1,'scaling':1.}),('scale',{'scaling':.5}),
            ('softcap',{'scaling':1.,'softcap':30.}),('probability export',{'scaling':1.,'output_attentions':True})]:
            reject('unsupported '+name,lambda kwargs=kwargs:candidate.attention_forward(types.SimpleNamespace(num_key_value_groups=8),q,k,v,mask,**kwargs))
        torch.backends.cuda.matmul.allow_tf32=True
        reject('TF32 enabled guard',lambda:candidate.attention_forward(types.SimpleNamespace(num_key_value_groups=8),q,k,v,mask,scaling=1.))
        torch.backends.cuda.matmul.allow_tf32=False
        with torch.no_grad():
            y,weights=candidate.attention_forward(types.SimpleNamespace(num_key_value_groups=8),q,k,v,mask,scaling=1.)
            check('noGrad eager tiles original BF16 score-only result',y.dtype==torch.bfloat16 and weights is None and not y.requires_grad)
    finally:
        candidate.QUERY_TILE=previous_tile;native._active_calls=previous_calls
        for (owner,name),value in zip(flags,previous):setattr(owner,name,value)
    check('all temporary flags/methods/query512 restored; no CUDA',candidate.QUERY_TILE==512 and model.repeat_kv is repeat
          and candidate._tile is original_tile and not torch.cuda.is_initialized() and all(getattr(o,n)==v for (o,n),v in zip(flags,previous)))
    result={'schema':'e2b_query_tiled_attention_fp64_CPU_source_semantic_admission_proof_v1','status':'PASS','checks':checks,'checks_count':len(checks),
        'worker_sha256':r.sha(worker.__file__),'kernel_sha256':r.sha(worker.KERNEL),'reader_sha256':r.sha(r.__file__),
        'proof_source_sha256':r.sha(__file__),'source_generated_run_sha256':hashlib.sha256(source.encode()).hexdigest(),
        'CPU_tiny_numerical_metrics':tiny_metrics,'kernel_declared_seams':KERNEL_SEAMS,
        'CPU':{'wall_seconds':time.monotonic()-began,'affinity':sorted(os.sched_getaffinity(0)),
            'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,'math_threads':1,'GPU_HTTP_Docker_calls':0,'CUDA_initialized':False},
        'scope':'Real tiny CPU T1/5/17 BF16 incoming/full F64 reference semantic metrics, temporary query8 restored512. Synthetic exact prospective archive/resource/header admission. No retained actual four-case new GPU outputs or full F64 reference recomputation assessed.'}
    assert result['CPU']['wall_seconds']<110 and result['CPU']['peak_RSS_bytes']<2*2**30
    signal.setitimer(signal.ITIMER_REAL,0);return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();result=run()
    with a.output.open('x') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps({'status':result['status'],'checks':result['checks_count'],'CPU':result['CPU']}))
