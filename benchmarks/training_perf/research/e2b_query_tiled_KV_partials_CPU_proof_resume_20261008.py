"""Small actual CPU hook/rounding proof plus synthetic archive admission; no new fixtures or CUDA."""
import argparse
import ast
import copy
from contextlib import redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import resource
import struct
import sys
import tempfile
import time
import types
from unittest.mock import patch
import numpy as np
import e2b_query_tiled_KV_partials_operation_resume_20261008 as worker
import e2b_query_tiled_KV_partials_readout_resume_20261008 as r
from sft31_sdpa_fp64_reference_v1 import rounding

HERE=Path(__file__).resolve().parent

def run():
    began=time.monotonic();checks=[]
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
        check(name+' defaultoff remains before frameworks',('false' in stream.getvalue()) and 'torch' not in sys.modules)
    source=worker.source();compile(source,'<source-proof>','exec')
    tree=ast.parse(source);imports={n.names[0].name for n in ast.walk(tree) if isinstance(n,ast.Import)}
    check('original source-derived run compiles and preserves torch/autograd/math source','torch' in imports
          and "gradients=torch.autograd.grad(y,leaves,grad_outputs=incoming)" in source
          and "from e2b_actor_density_v1 import inherited_leases,LAB,sample" in source)
    check('no generated operands or new reference matmuls', 'torch.randn' not in source and '.double()' not in source
          and "stored['input.'+key].to(device='cuda')" in source)
    scope={**vars(worker.original),'__file__':worker.__file__}
    admitted=types.FunctionType(worker.original.admit.__code__,scope)
    plan={'dispatch_allowed':True,'default_off':False,'worker_sha256':worker.sha(worker.__file__),
        'kernel_sha256':worker.sha(worker.KERNEL),'cases':worker.CASES,'policy':worker.POLICY,'physical_GPU':1,
        'UUID':worker.UUID,'source_sha256':{worker.__file__:worker.sha(worker.__file__)}}
    check('exact original preframework admission accepts own worker identity',admitted(plan,{'CUDA_VISIBLE_DEVICES':worker.UUID},{45}) is None)
    for name,change in [('defaultoff',{'dispatch_allowed':False}),('foreignworker',{'worker_sha256':'0'*64}),
        ('wrongGPU',{'physical_GPU':0}),('policy',{'policy':{}}),('cases',{'cases':[]})]:
        reject('preframework '+name,lambda change=change:admitted({**plan,**change},{'CUDA_VISIBLE_DEVICES':worker.UUID},{45}))
    reject('preframework wrong UUID',lambda:admitted(plan,{'CUDA_VISIBLE_DEVICES':'GPU-foreign'},{45}))
    reject('preframework CPU oversubscription',lambda:admitted(plan,{'CUDA_VISIBLE_DEVICES':worker.UUID},{45,46}))
    # Reuse the original full synthetic queue/archive block, changing only the declared output schema/name.
    prior_source=(HERE/'e2b_query_tiled_attention_readout_CPU_proof_resume_20261008.py').read_text()
    fn=next(n for n in ast.parse(prior_source).body if isinstance(n,ast.FunctionDef) and n.name=='run')
    block=next(n for n in fn.body if isinstance(n,ast.With) and 'TemporaryDirectory' in ast.unparse(n))
    code=ast.get_source_segment(prior_source,block)
    import textwrap
    code=textwrap.dedent(code).replace("'e2b_query_tiled_attention_operation_v1'","'e2b_query_tiled_shared_KV_partials_operation_v1'")
    code=code.replace("'worker/tiled-attention-operation.json'","'worker/shared-KV-partials-operation.json'")
    _,bits,_=rounding(np.ones((3,256),dtype=np.float64))
    exec(compile(code,__file__+':exact-old-full-synthetic-admission-new-route','exec'),{**globals(),**locals()})
    with tempfile.TemporaryDirectory() as d:
        arr=np.array([1.,-1.,0.,np.nextafter(np.float32(0),np.float32(1))],dtype='<f4')
        payload=arr.tobytes();h=json.dumps({'partial':{'dtype':'F32','shape':[4],'data_offsets':[0,len(payload)]}}).encode()
        p=Path(d)/'tiny.safetensors';p.write_bytes(struct.pack('<Q',len(h))+h+payload)
        metadata={'partial':{'dtype':'F32','shape':[4],'payload_sha256':hashlib.sha256(payload).hexdigest()}}
        check('new F32 parser exact finite subnormal/signed payload',np.array_equal(r.arrays(p,metadata)['partial'].view('<u4'),arr.view('<u4')))
        bad=copy.deepcopy(metadata);bad['partial']['dtype']='F64';reject('F32 parser wrong dtype',lambda:r.arrays(p,bad))
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    from transformers.models.gemma4 import modeling_gemma4 as model
    import e2b_query_tiled_attention_resume_20261008 as tiled
    import e2b_attention_candidate_v2_integration as native
    from e2b_query_tiled_KV_partials_resume_20261008 import observe
    check('actual CPU hook proof starts without CUDA initialization',not torch.cuda.is_initialized())
    repeat=model.repeat_kv;oldtile=tiled.QUERY_TILE;oldcalls=native._active_calls
    flags=[(torch.backends.cuda.matmul,'allow_tf32'),(torch.backends.cudnn,'allow_tf32'),
        (torch.backends.cuda.matmul,'allow_fp16_reduced_precision_reduction'),(torch.backends.cuda.matmul,'allow_bf16_reduced_precision_reduction')]
    previous=[getattr(owner,name) for owner,name in flags]
    try:
        for owner,name in flags:setattr(owner,name,False)
        native._active_calls=None;tiled.QUERY_TILE=2
        for tokens,dim in [(1,256),(5,256),(5,512)]:
            generator=torch.Generator().manual_seed(732100+tokens+dim)
            def represented(shape):return (torch.randn(shape,generator=generator)*.125).to(torch.bfloat16)
            inputs=[represented((1,8,tokens,dim)),represented((1,1,tokens,dim)),represented((1,1,tokens,dim))]
            incoming=represented((1,tokens,8,dim));rows=torch.arange(tokens)[:,None];cols=torch.arange(tokens)[None,:]
            mask=torch.where(cols<=rows,0.,torch.finfo(torch.bfloat16).min).to(torch.bfloat16)[None,None]
            for arm,function in [('native',native.attention_forward),('tiled',tiled.attention_forward)]:
                def operation(observed):
                    leaves=[x.detach().requires_grad_() for x in inputs]
                    if observed:
                        with observe(tokens,dim) as capture:
                            y,_=function(types.SimpleNamespace(num_key_value_groups=8,layer_idx=0),*leaves,mask,dropout=0.,scaling=1.,softcap=None)
                            grads=torch.autograd.grad(y,leaves,grad_outputs=incoming)
                        return (y,*grads),capture
                    y,_=function(types.SimpleNamespace(num_key_value_groups=8,layer_idx=0),*leaves,mask,dropout=0.,scaling=1.,softcap=None)
                    return (y,*torch.autograd.grad(y,leaves,grad_outputs=incoming)),None
                control,_=operation(False);observed,capture=operation(True)
                check(f'{arm} T{tokens} D{dim} observed full Y/grad bytes unchanged',all(torch.equal(a.view(torch.uint8),b.view(torch.uint8)) for a,b in zip(control,observed)))
                check(f'{arm} T{tokens} D{dim} actual before/after callbacks+restore',len(capture.calls)==2 and len(capture.callbacks)==4 and capture.original_repeat_kv_restored and model.repeat_kv is repeat)
                for key,gradient in zip(('gK32','gV32'),observed[2:]):
                    shared=capture.partials['shared_'+key];expanded=capture.partials['expanded_'+key]
                    check(f'{arm} T{tokens} {key} actual shared32 matches native sum',torch.equal(expanded.sum(dim=1,keepdim=True).view(torch.uint8),shared.view(torch.uint8)))
                    check(f'{arm} T{tokens} {key} native BF16 leaf boundary reproduced',torch.equal(shared.to(torch.bfloat16).view(torch.uint8),gradient.view(torch.uint8)))
        try:
            with observe(5,256):raise RuntimeError('intentional callback-scope failure')
        except RuntimeError:pass
        check('exception restores original module method',model.repeat_kv is repeat)
    finally:
        tiled.QUERY_TILE=oldtile;native._active_calls=oldcalls
        for (owner,name),value in zip(flags,previous):setattr(owner,name,value)
    check('all CPU proof state restored and CUDA never initialized',not torch.cuda.is_initialized() and tiled.QUERY_TILE==512 and model.repeat_kv is repeat)
    # Exact targeted sum uses source-pinned dyadic RNE, not a F64->F32 round trip.
    new={};original={'reference64.gV':np.ones((1,1,1,1),dtype=np.float64)}
    partial=np.array([1.,-1.,2**-24,2**-24,0.,0.,0.,0.],dtype=np.float32).reshape(1,8,1,1)
    new.update({'native.expanded_gV32':partial,'native.shared_gV32':partial.sum(axis=1,keepdims=True),
        'native.gV':rounding(partial.sum(axis=1,keepdims=True).astype(np.float64))[1]})
    diagnostic=r.targeted(original,new,'native',{'case':'tiny','output':'gV','key':0,'feature':0})
    check('targeted same-F32-partial exact signed dyadic sum',diagnostic['same_partial_F64_fsum']==2**-23 and diagnostic['same_partial_exact_BF16_RNE_value']==2**-23)
    result={'schema':'e2b_query_tiled_KV_partials_CPU_source_hook_admission_proof_v1','status':'PASS','checks':checks,'checks_count':len(checks),
        'worker_sha256':r.sha(worker.__file__),'observer_sha256':r.sha(HERE/'e2b_query_tiled_KV_partials_resume_20261008.py'),
        'reader_sha256':r.sha(r.__file__),'proof_source_sha256':r.sha(__file__),'source_generated_run_sha256':hashlib.sha256(source.encode()).hexdigest(),
        'CPU':{'wall_seconds':time.monotonic()-began,'affinity':sorted(os.sched_getaffinity(0)),
            'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,'math_threads':1,'GPU_HTTP_Docker_calls':0,'CUDA_initialized':False},
        'scope':'New passive-hook semantics verified on actual tiny Torch CPU; native/tiled original bodies unchanged, temporary tile2 restored512. Synthetic full archive/resource admission reuses original block with exactly schema/name changes. No retained actual inputs, new GPU outputs, full F64 references or timing assessed.'}
    assert result['CPU']['wall_seconds']<110 and result['CPU']['peak_RSS_bytes']<2*2**30
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();result=run()
    with a.output.open('x') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps({'status':result['status'],'checks':result['checks_count'],'CPU':result['CPU']}))
