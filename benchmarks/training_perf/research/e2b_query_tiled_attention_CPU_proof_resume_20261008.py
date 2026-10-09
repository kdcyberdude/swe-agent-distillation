"""Tiny CPU native/tiled/F64 VJPs and source guards; no model or CUDA."""
import ast
import copy
import importlib.util
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time
from types import SimpleNamespace

HERE=Path(__file__).resolve().parent
KERNEL=HERE/'e2b_query_tiled_attention_resume_20261008.py'
OP=HERE/'e2b_query_tiled_attention_operation_resume_20261008.py'
MEM=HERE/'e2b_query_tiled_attention_fullmodel_memory_resume_20261008.py'


def run():
    began=time.monotonic();checks=[]
    def check(name,ok):
        assert ok,name
        checks.append({'name':name,'passed':True})
    def reject(name,callback):
        try:callback()
        except ValueError:check(name,True)
        else:check(name,False)
    for path in (OP,MEM):
        child=subprocess.run([sys.executable,str(path)],capture_output=True,text=True,check=True,timeout=5,
            env={**os.environ,'CUDA_VISIBLE_DEVICES':''})
        check(path.name+' defaultoff',bool(json.loads(child.stdout)))
    seams=json.loads((HERE/'e2b-query-tiled-attention-fullmodel-memory-resume-20261008-source-seams-v1.json').read_text())
    text=Path(seams['basis']).read_text()
    for before,after in seams['seams']:text=text.replace(before,after)
    check('whole-model source equals explicit declared seams only',text==MEM.read_text())
    raw=KERNEL.read_text();tree=ast.parse(raw)
    forward=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='attention_forward')
    loop=next(n for n in forward.body if isinstance(n,ast.For) and ast.unparse(n.target)=='start')
    check('F32 Q/K/V cast nodes before every tile checkpoint',raw.index('query32 = query.float()')<raw.index('for start in range')
          and 'key.float()' not in ast.unparse(loop) and 'value.float()' not in ast.unparse(loop))
    check('original full key set and mask row-only slice', 'attention_mask[:, :, start:stop, :]' in raw
          and 'keys32.transpose(2, 3)' in raw and 'softmax(scores, dim=-1, dtype=torch.float32)' in raw)
    check('BF16 cast before original transpose/contiguous output', 'values32).to(output_dtype)' in raw
          and 'torch.cat(outputs, dim=2).transpose(1, 2).contiguous()' in raw)
    import torch
    import numpy as np
    from transformers.models.gemma4.modeling_gemma4 import repeat_kv
    import e2b_attention_candidate_v2_integration as native
    import e2b_query_tiled_attention_resume_20261008 as candidate
    from sft31_sdpa_fp64_reference_v1 import rounding
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    check('no CUDA initialization before CPU proof',not torch.cuda.is_initialized())
    previous=torch.backends.cuda.matmul.allow_tf32;torch.backends.cuda.matmul.allow_tf32=False
    previous_tile=candidate.QUERY_TILE;candidate.QUERY_TILE=8
    try:
        for tokens,dim,window in [(1,256,None),(5,512,None),(17,256,3)]:
            generator=torch.Generator(device='cpu').manual_seed(731900+tokens)
            def bf(shape):return (torch.randn(shape,generator=generator)*.125).to(torch.bfloat16)
            operands=[bf((1,8,tokens,dim)),bf((1,1,tokens,dim)),bf((1,1,tokens,dim))]
            incoming=bf((1,tokens,8,dim));rows=torch.arange(tokens)[:,None];cols=torch.arange(tokens)[None,:]
            allowed=cols<=rows
            if window is not None:allowed=allowed&((rows-cols)<window)
            mask=torch.where(allowed,0.,torch.finfo(torch.bfloat16).min).to(torch.bfloat16)[None,None,:,:]
            ref=[x.double().detach().requires_grad_() for x in operands]
            p=torch.softmax(ref[0]@repeat_kv(ref[1],8).transpose(2,3)+mask.double(),dim=-1)
            y=(p@repeat_kv(ref[2],8)).transpose(1,2).contiguous()
            reference=[y,*torch.autograd.grad(y,ref,grad_outputs=incoming.double())]
            for arm,function in [('native',native.attention_forward),('tiled',candidate.attention_forward)]:
                leaves=[x.detach().requires_grad_() for x in operands]
                output,_=function(SimpleNamespace(num_key_value_groups=8),*leaves,mask,scaling=1.,dropout=0.,softcap=None)
                outputs=[output,*torch.autograd.grad(output,leaves,grad_outputs=incoming)]
                for name,actual,ideal in zip(('Y','gQ','shared_gK','shared_gV'),outputs,reference):
                    values=actual.detach().double().numpy().reshape(-1,dim);ideal=ideal.detach().numpy().reshape(-1,dim)
                    _,_,spacing=rounding(ideal);rms=np.sqrt(np.mean(ideal*ideal))
                    rowrms=np.sqrt(np.mean(ideal*ideal,axis=1));rowerror=np.sqrt(np.mean((values-ideal)**2,axis=1))
                    check(f'{arm} T{tokens}D{dim} {name} fixed coordinate+each-row F64 gates',
                        bool(np.all(np.abs(values-ideal)<=1.5*spacing+1e-6*rms)
                             and np.all(rowerror<=.0045*rowrms)))
            leaves=[x.detach().requires_grad_() for x in operands]
            from torch.utils.checkpoint import checkpoint
            def outer(q,k,v):return candidate.attention_forward(SimpleNamespace(num_key_value_groups=8),q,k,v,mask,
                                                            scaling=1.,dropout=0.,softcap=None)[0]
            result=checkpoint(outer,*leaves,use_reentrant=False)
            gradients=torch.autograd.grad(result,leaves,grad_outputs=incoming)
            check(f'T{tokens} nested original outer checkpoint complete finite local VJP',all(torch.isfinite(g).all() for g in gradients))
        q,k,v=operands
        for name,kwargs in [('dropout',{'dropout':.1,'scaling':1.}),('scale',{'scaling':.5}),
                            ('softcap',{'scaling':1.,'softcap':30.}),('probability export',{'scaling':1.,'output_attentions':True})]:
            reject('reject unsupported '+name,lambda kwargs=kwargs:candidate.attention_forward(SimpleNamespace(num_key_value_groups=8),q,k,v,mask,**kwargs))
        torch.backends.cuda.matmul.allow_tf32=True
        reject('reject TF32 enabled',lambda:candidate.attention_forward(SimpleNamespace(num_key_value_groups=8),q,k,v,mask,scaling=1.))
        torch.backends.cuda.matmul.allow_tf32=False
        with torch.no_grad():
            result,weights=candidate.attention_forward(SimpleNamespace(num_key_value_groups=8),q,k,v,mask,scaling=1.)
            check('noGrad eager tile path no fake probability export',result.dtype==torch.bfloat16 and not result.requires_grad and weights is None)
    finally:
        candidate.QUERY_TILE=previous_tile;torch.backends.cuda.matmul.allow_tf32=previous
    check('production query512 constant restored',candidate.QUERY_TILE==512)
    check('no CUDA initialization after all CPU tests',not torch.cuda.is_initialized())
    check('all8192 learner guards remain unchanged',"'original_learner8192_guard_modified': False" in MEM.read_text())
    import hashlib
    sha=lambda path:hashlib.sha256(Path(path).read_bytes()).hexdigest()
    return {'schema':'e2b_query_tiled_CPU_source_math_proof_v1','status':'PASS','checks':checks,'checks_count':len(checks),
        'kernel_sha256':sha(KERNEL),'operation_worker_sha256':sha(OP),'memory_worker_sha256':sha(MEM),
        'proof_source_sha256':sha(__file__),'CPU_affinity':sorted(os.sched_getaffinity(0)),
        'wall_seconds':time.monotonic()-began,'maximum_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        'Torch_CPU_only':True,'CUDA_initialized':torch.cuda.is_initialized(),'GPU_HTTP_Docker_model_calls':0,
        'scope':'Generated T1/5/17 CPU operands and temporary tile8 test tail/mask/GQA/full-key/nested checkpoint; production query512 generated CUDA and actual13187 model remain unqualified.'}


if __name__=='__main__':print(json.dumps(run(),indent=2,sort_keys=True))
