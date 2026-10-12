"""Same captured32K VJP: native BOOL mask versus stock window None and S1."""
import ast
import inspect
import math
import time
from types import FunctionType

base=__import__('baseline32k-small-sft-window-attention-operation-v1')
old=__import__('baseline32k-small-sft-window-attention-screen-v1')
private=__import__('baseline32k-large-attention-fused-op-numerical-worker-v2').private
create_S1=private(base.create,[('num_splits_key=None','num_splits_key=1')],dict(vars(base)))
POLICY=dict(old.POLICY,reference_precision='Same original native BF16 complete FW/VJP; absoluteFP32 held',
    qualification='Diagnostic native agreement only; no numerical/quality/timing promotion',
    deterministic_algorithms=False,maximum_repeats_per_family=2)
LIMITS=dict(worker_seconds=70,controller_seconds=80,queue_seconds=90,
    worker_RAM_bytes=4*2**30,GPU_bytes=8*2**30,output_bytes=256*2**20)
MAX_WORKSPACE_BYTES=512*2**20
TOKENS=32212
node=next(n for n in ast.parse(inspect.getsource(old.run)).body[0].body
    if isinstance(n,ast.FunctionDef) and n.name=='metrics')
scope=dict(math=math,POLICY=POLICY)
exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),__file__+':original_metrics','exec'),scope)
metrics_code=scope['metrics'].__code__


def workspace_bound(tokens=TOKENS):
    # Paid genericB128x64/256threads source footprint, including locks/pad.
    # Actual allocator peak is checked separately; compiled dispatch is unknown.
    dq=8*((tokens+127)//128)*4*(16+4*128*64)
    kv=8*2*25*64*256*4
    if dq+kv>MAX_WORKSPACE_BYTES:raise ValueError('Declared stock FP32 workspace forecast exceeds512MiB')
    return dict(dQ_bytes=dq,dK_dV_bytes=kv,total_bytes=dq+kv,
        source_geometry=[128,64,256],predicted_max_splits=25,compiled_allocation_measured=False)


def native_mask(torch,device):
    from transformers.masking_utils import sliding_window_causal_mask_function
    predicate=sliding_window_causal_mask_function(512)
    mask=torch.empty((1,1,TOKENS,TOKENS),dtype=torch.bool,device=device)
    keys=torch.arange(TOKENS,device=device)[None,:]
    for begin in range(0,TOKENS,128):
        end=min(begin+128,TOKENS);queries=torch.arange(begin,end,device=device)[:,None]
        mask[0,0,begin:end].copy_(predicate(0,0,queries,keys))
    return mask


def run(torch,query,key,value,incoming,mask,*,enabled=False):
    if enabled is not True:raise ValueError('Explicit actual32K local diagnostic required')
    if (torch.are_deterministic_algorithms_enabled() or torch.backends.cuda.matmul.allow_tf32
        or torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
        or torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction):
        raise ValueError('Original ordinaryFalse/noTF32/reduced-reduction cohort before all families')
    if (tuple(query.shape)!=(1,8,TOKENS,256)
        or tuple(key.shape)!=(1,1,TOKENS,256) or tuple(value.shape)!=(1,1,TOKENS,256)
        or tuple(incoming.shape)!=(1,TOKENS,8,256) or tuple(mask.shape)!=(1,1,TOKENS,TOKENS)
        or mask.dtype!=torch.bool):raise ValueError('Exact retained32K geometry/source-derived BOOL mask')
    from torch.nn.attention import sdpa_kernel,SDPBackend
    began=time.monotonic();forecast=workspace_bound();peaks=[]
    def peak(stage):
        used=torch.cuda.memory_reserved();high=torch.cuda.max_memory_reserved()
        if used>LIMITS['GPU_bytes'] or high>LIMITS['GPU_bytes']:raise ValueError('Actual8GiB allocator bound')
        peaks.append(dict(stage=stage,reserved_bytes=used,peak_reserved_bytes=high))
    metric=FunctionType(metrics_code,dict(scope,torch=torch),'metrics')
    def repeat(tensor):
        batch,heads,length,dimension=tensor.shape
        return tensor[:,:,None,:,:].expand(batch,heads,8,length,dimension).reshape(batch,heads*8,length,dimension)
    def native(q,k,v):
        with sdpa_kernel(backends=[SDPBackend.EFFICIENT_ATTENTION]):
            return torch.nn.functional.scaled_dot_product_attention(q,repeat(k),repeat(v),
                attn_mask=mask,dropout_p=0.,is_causal=False,scale=1.).transpose(1,2).contiguous()
    functions=dict(native_sliding_mask=native,window_None=base.create(torch,enabled=True),
        window_S1=create_S1(torch,enabled=True))
    def execute(name):
        peak(name+':before');operands=tuple(t.detach().requires_grad_(True) for t in (query,key,value))
        output=functions[name](*operands);gradients=torch.autograd.grad(output,operands,incoming)
        peak(name+':after')
        return dict(zip(('Y','dQ','dK','dV'),(output.detach(),*(g.detach() for g in gradients))))
    control=execute('native_sliding_mask')
    repeated=execute('native_sliding_mask')
    native_repeat={name:metric(name,repeated[name],control[name]) for name in control};del repeated
    comparisons={};repeats={};blocks={}
    for family in ('window_None','window_S1'):
        actual=execute(family)
        comparisons[family]={name:metric(name,actual[name],control[name]) for name in control}
        block_rows=[]
        for begin in range(0,TOKENS,128):
            end=min(begin+128,TOKENS);a=actual['dQ'][:,:,begin:end].float();b=control['dQ'][:,:,begin:end].float();d=a-b
            if not bool(torch.isfinite(a).all().item() and torch.isfinite(b).all().item()):
                block_rows.append(dict(query_start=begin,query_end=end,finite=False,relative_L2=None,
                    maximum_absolute_delta=None,reference_norm=None));continue
            norm=float(b.square().sum().item());error=float(d.square().sum().item())
            block_rows.append(dict(query_start=begin,query_end=end,reference_norm=math.sqrt(norm),
                relative_L2=math.sqrt(error/norm) if norm else 0. if not error else None,
                maximum_absolute_delta=float(d.abs().max().item()),reference_nonzero=int(torch.count_nonzero(b).item()),
                candidate_nonzero=int(torch.count_nonzero(a).item())))
        blocks[family]=block_rows
        second=execute(family)
        repeats[family]={name:metric(name,second[name],actual[name]) for name in actual};del second,actual
        peak(family+':metrics')
    del control
    return dict(schema='current32K_local_window_complete_VJP_diagnostic_v1',status='completed_native_comparison',
        native_agreement_pass=all(row['passed'] for family in comparisons.values() for row in family.values()),
        policy=POLICY,comparisons_to_native=comparisons,native_repeat=native_repeat,window_repeat=repeats,
        per128_query_block_dQ=blocks,source_derived_BOOL_mask=True,actual_captured_mask=False,
        original_mask_predicate='j<=i andj>i-512',actual_tokens=TOKENS,context_limit=32768,
        explicit_window_backward_splits={'window_None':None,'window_S1':1},deterministic_algorithms=False,
        workspace_source_forecast=forecast,workspace_actual_bytes=None,actual_dispatch_or_profiler=None,
        memory_checks=peaks,peak_reserved_bytes=torch.cuda.max_memory_reserved(),seconds=time.monotonic()-began,
        FP32_oracle_rerun=False,operation_numerical_qualified=False,training_quality_qualified=False,
        current32K_performance_qualified=False,useful_MFU=None,whole_training_speedup=None,
        scope='Candidate warmup primal/incoming from real failed32K pilot. Same represented operands, native source mask, completeVJP; no model rerun or qualification promotion.')


if __name__=='__main__':print('{"default_off":true,"framework_imports":0,"GPU_calls":0}')
