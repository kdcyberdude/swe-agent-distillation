"""Default-off actual FA4 complete-VJP adapter for the retained D256 local case."""
from types import SimpleNamespace
import math
import signal
import time

original=__import__('baseline32k-small-sft-window32k-diagnostic-operation-v1')
private=__import__('baseline32k-large-attention-fused-op-numerical-worker-v2').private
TOKENS=original.TOKENS
LIMITS=dict(original.LIMITS,worker_seconds=100,controller_seconds=110,queue_seconds=120,
    worker_RAM_bytes=8*2**30,import_seconds=15,compile_seconds=55,reference_comparison_seconds=20,
    compiler_cache_bytes=3*2**30,output_bytes=256*2**20,disk_headroom_bytes=8*2**30)
POLICY=dict(original.POLICY,reference_precision='Tiled local FP32 FW/input-VJP on identical represented BF16 inputs/incoming',
    qualification='Operation-only absolute and native agreement; training/quality/performance held')
native_mask=original.native_mask
workspace_bound=original.workspace_bound
PARAMETERS=dict(softmax_scale=1.0,causal=True,window_size=(511,0),softcap=0.0,
    num_splits=1,deterministic=False,return_lse=False)

def create(torch,binding,*,enabled=False):
    if enabled is not True:raise ValueError('Explicit same-input FA4 operation admission required')
    if torch.cuda.get_device_capability(0)!=(12,0):raise ValueError('Pinned FA4 BW requires actual SM120; no arch override')
    def attention(query,key,value):
        if (tuple(query.shape)!=(1,8,TOKENS,256) or tuple(key.shape)!=(1,1,TOKENS,256)
            or key.shape!=value.shape or any(t.dtype!=torch.bfloat16 or not t.is_cuda
                or t.device!=query.device or t.stride(-1)!=1 for t in (query,key,value))):
            raise ValueError('Exact current32K represented BF16/Q8KV1/D256 original layouts')
        # FA4 public autograd returns (BTHD output, LSE), including when return_lse=False.
        result=binding.flash_attn_func(query.transpose(1,2),key.transpose(1,2),value.transpose(1,2),**PARAMETERS)
        if not isinstance(result,tuple) or len(result)!=2:raise ValueError('Pinned actual FA4 tuple return contract')
        return result[0]
    return attention

def reference(torch,query,key,value,incoming):
    # Each block includes the union of exactly its allowed causal512 keys.
    # FP32 QK/softmax/AV and analytical input VJP; no BF16 intermediate packing.
    y=torch.empty((1,TOKENS,8,256),dtype=torch.float32,device=query.device)
    dq=torch.zeros(query.shape,dtype=torch.float32,device=query.device)
    dk=torch.zeros(key.shape,dtype=torch.float32,device=key.device)
    dv=torch.zeros(value.shape,dtype=torch.float32,device=value.device)
    with torch.no_grad():
        for start in range(0,TOKENS,128):
            end=min(TOKENS,start+128);left=max(0,start-511);right=end
            q=query[:,:,start:end].float();k=key[:,:,left:right].float();v=value[:,:,left:right].float()
            g=incoming[:,start:end].transpose(1,2).float()
            qi=torch.arange(start,end,device=query.device)[:,None]
            kj=torch.arange(left,right,device=query.device)[None,:]
            allowed=(kj<=qi)&(kj>qi-512)
            scores=torch.matmul(q,k.transpose(-1,-2)).masked_fill(~allowed,float('-inf'))
            p=torch.softmax(scores,dim=-1)
            y[:,start:end]=torch.matmul(p,v).transpose(1,2)
            dp=torch.matmul(g,v.transpose(-1,-2));ds=p*(dp-(dp*p).sum(dim=-1,keepdim=True))
            dq[:,:,start:end]=torch.matmul(ds,k)
            dk[:,:,left:right]+=torch.matmul(ds.transpose(-1,-2),q).sum(dim=1,keepdim=True)
            dv[:,:,left:right]+=torch.matmul(p.transpose(-1,-2),g).sum(dim=1,keepdim=True)
    return dict(Y=y,dQ=dq,dK=dk,dV=dv)

def remaining(deadline,maximum):
    value=min(maximum,deadline-time.monotonic())
    if value<=0:raise TimeoutError('FA4 phase/worker deadline')
    signal.alarm(max(1,math.ceil(value)))

def cold_execute(execute,family,deadline):
    began=time.monotonic();remaining(deadline,55)
    try:
        value=execute(family)
        if time.monotonic()-began>55:raise TimeoutError('FA4 first FW/BW compilation55s')
        return value
    finally:remaining(deadline,100)

def configure(binding,deadline,*,enabled=False):
    if enabled is not True:raise ValueError('Explicit privately configured FA4 backend required')
    before="    functions=dict(native_sliding_mask=native,window_None=base.create(torch,enabled=True),\n        window_S1=create_S1(torch,enabled=True))"
    edits=[(before,"    functions=dict(native_sliding_mask=native,fa4_sm120=create(torch,binding,enabled=True))"),
        ("for family in ('window_None','window_S1'):","for family in ('fa4_sm120',):"),
        ("schema='current32K_local_window_complete_VJP_diagnostic_v1'","schema='current32K_local_FA4_complete_VJP_diagnostic_v1'"),
        ("explicit_window_backward_splits={'window_None':None,'window_S1':1}","FA4_parameters=PARAMETERS"),
        ("    comparisons={};repeats={};blocks={}","    comparisons={};repeats={};blocks={};absolute={};reference_seconds=None"),
        ("        actual=execute(family)",
         "        actual=cold_execute(execute,family,deadline)\n        reference_began=time.monotonic();remaining(deadline,20)\n        ideal=reference(torch,query,key,value,incoming)\n        absolute['native']={name:metric(name,control[name],ideal[name]) for name in ideal}\n        absolute[family]={name:metric(name,actual[name],ideal[name]) for name in ideal}\n        del ideal"),
        ("        peak(family+':metrics')", "        peak(family+':metrics')\n        reference_seconds=time.monotonic()-reference_began\n        if reference_seconds>20:raise TimeoutError('Reference/comparison20s')\n        remaining(deadline,100)"),
        ("        FP32_oracle_rerun=False,operation_numerical_qualified=False,training_quality_qualified=False,",
         "        comparisons_to_FP32=absolute,reference_comparison_seconds=reference_seconds,\n        FP32_oracle_rerun=True,operation_numerical_qualified=all(row['passed'] for rows in absolute.values() for row in rows.values()),training_quality_qualified=False,"),
        ("scope='Candidate warmup primal/incoming from real failed32K pilot. Same represented operands, native source mask, completeVJP; no model rerun or qualification promotion.'",
         "scope='Same retained candidate-warmup QKV/incoming; original native BOOLmask vs actual privately configured SM120 FA4 FW+VJP and tiledFP32 reference. Operation comparisons only; no arch override, fullmodel/training/performance promotion.'")]
    run=private(original.run,edits,dict(binding=binding,create=create,POLICY=POLICY,PARAMETERS=PARAMETERS,
        LIMITS=LIMITS,reference=reference,remaining=remaining,cold_execute=cold_execute,deadline=deadline))
    return SimpleNamespace(run=run,POLICY=POLICY,LIMITS=LIMITS,native_mask=native_mask,workspace_bound=workspace_bound)

if __name__=='__main__':print('{"default_off":true,"GPU_calls":0,"framework_imports":0}')
