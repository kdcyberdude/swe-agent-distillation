"""Default-off stock global D512 backward splits8/16; native agreement only."""
import math
import statistics
import time

SPLITS = (8, 16)
POLICY = dict(relative_L2_max={'Y':.01,'dQ':.02,'dK':.02,'dV':.02},
    coordinate_bound={'Y':dict(reference_absolute_factor=.03125,reference_RMS_factor=.00390625),
        'dQ_dK_dV':dict(reference_absolute_factor=.0625,reference_RMS_factor=.0078125)},
    finite_required=True,whole_zero_reference_requires_whole_zero=True,
    observed_zero_reference_rows='Diagnostic only; cancellation-zero is not structural-zero evidence',
    maximum_timing_pairs=3,stop_clearly_slower_ratio=1.25,
    reference='Same represented-input native default VJP; no absolute FP32 oracle or quality qualification',
    deterministic_algorithms=False)
LIMITS = dict(worker_seconds=90,controller_seconds=110,queue_seconds=120,
    worker_RAM_bytes=4*2**30,GPU_bytes=8*2**30,output_bytes=256*2**20)


def validate_operands(torch,query,key,value,bias):
    if (query.ndim!=4 or tuple(query.shape[:2])!=(1,8) or query.shape[-1]!=512
        or not 0<query.shape[2]<=32768 or tuple(key.shape)!=(1,1,query.shape[2],512)
        or key.shape!=value.shape or tuple(bias.shape)!=(1,1,query.shape[2],query.shape[2])
        or bias.requires_grad or any(t.dtype!=torch.bfloat16 or not t.is_cuda
            or t.device!=query.device or t.stride(-1)!=1 for t in (query,key,value,bias))):
        raise ValueError('Original unpadded BF16 global8:1 D512, exact additive bias')


def prepare_bias(torch,bias,query,key):
    # Exact stock attention.cpp preprocess_mask<8>: preserve logical entries.
    if any(stride%8 for stride in bias.stride()[:-1]) or bias.stride(-1)!=1:
        size=bias.shape[-1]
        bias=torch.nn.functional.pad(bias,(0,8-size%8))[...,:size]
    return bias.expand(query.shape[0],query.shape[1],query.shape[2],key.shape[2])


def create(torch, *, num_splits_key=None, enabled=False):
    if enabled is not True or num_splits_key not in (None, *SPLITS):
        raise ValueError('Explicit bounded default/8/16 stock backward operation required')
    class Split(torch.autograd.Function):
        @staticmethod
        def forward(ctx, query, key, value, bias):
            output,lse,seed,offset,maximum_q,maximum_k = torch.ops.aten._efficient_attention_forward(
                query,key,value,bias,None,None,None,None,0.0,0,True,scale=1.,window_size=None)
            ctx.save_for_backward(query,key,value,bias,output,lse,seed,offset)
            ctx.maximum_q,ctx.maximum_k=maximum_q,maximum_k
            return output

        @staticmethod
        @torch.autograd.function.once_differentiable
        def backward(ctx, incoming):
            query,key,value,bias,output,lse,seed,offset=ctx.saved_tensors
            dq,dk,dv,_=torch.ops.aten._efficient_attention_backward(
                incoming,query,key,value,bias,output,None,None,ctx.maximum_q,ctx.maximum_k,
                lse,0.0,seed,offset,0,False,scale=1.,num_splits_key=num_splits_key,
                window_size=None,shared_storage_dqdkdv=False)
            return (*(gradient if needed else None for gradient,needed
                in zip((dq,dk,dv),ctx.needs_input_grad[:3])),None)

    def attention(query,key,value,bias):
        validate_operands(torch,query,key,value,bias)
        def repeat(tensor):
            batch,heads,tokens,dimension=tensor.shape
            return tensor[:,:,None,:,:].expand(batch,heads,8,tokens,dimension).reshape(batch,heads*8,tokens,dimension)
        return Split.apply(query.transpose(1,2),repeat(key).transpose(1,2),repeat(value).transpose(1,2),
            prepare_bias(torch,bias,query,key))
    return attention


def run(torch,query,key,value,incoming,mask,*,enabled=False):
    if enabled is not True:
        raise ValueError('Explicit bounded global key-split operation screen required')
    # Declare this original full-SFT cohort before BOTH native and candidates.
    # No strict-mode operation is run and then silently reinterpreted/toggled.
    if (torch.are_deterministic_algorithms_enabled()
        or torch.backends.cuda.matmul.allow_tf32
        or torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
        or torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction):
        raise ValueError('Original ordinary full-SFT deterministic=False, no TF32/reduced-precision GEMM cohort')
    from torch.nn.attention import sdpa_kernel,SDPBackend
    validate_operands(torch,query,key,value,mask)
    if (tuple(incoming.shape)!=(1,query.shape[2],8,512) or incoming.dtype!=torch.bfloat16
        or not incoming.is_cuda or incoming.device!=query.device or incoming.stride(-1)!=1):
        raise ValueError('Same represented dense B,T,H,D incoming gradient')
    began=time.monotonic()
    candidates={split:create(torch,num_splits_key=split,enabled=True) for split in (None,*SPLITS)}
    def repeat(tensor):
        batch,heads,tokens,dimension=tensor.shape
        return tensor[:,:,None,:,:].expand(batch,heads,8,tokens,dimension).reshape(batch,heads*8,tokens,dimension)
    def native(q,k,v,bias):
        with sdpa_kernel(backends=[SDPBackend.EFFICIENT_ATTENTION]):
            return torch.nn.functional.scaled_dot_product_attention(q,repeat(k),repeat(v),
                attn_mask=bias,dropout_p=0.,is_causal=False,scale=1.).transpose(1,2).contiguous()
    def execute(function,*,timed=False):
        operands=tuple(t.detach().requires_grad_(True) for t in (query,key,value))
        if timed:
            start,middle,end=(torch.cuda.Event(enable_timing=True) for _ in range(3));start.record()
        y=function(*operands,mask)
        if timed:middle.record()
        gradients=torch.autograd.grad(y,operands,incoming)
        if timed:
            end.record();end.synchronize()
            timing=dict(forward_ms=start.elapsed_time(middle),backward_ms=middle.elapsed_time(end),total_ms=start.elapsed_time(end))
        else:timing=None
        return dict(zip(('Y','dQ','dK','dV'),(y.detach(),*(g.detach() for g in gradients)))),timing
    def metrics(label,test,reference):
        if not bool(torch.isfinite(test).all().item() and torch.isfinite(reference).all().item()):
            return dict(passed=False,finite=False,relative_L2=None,coordinate_outliers=None)
        x,y=test.float(),reference.float();delta=x-y;norm=float(y.square().sum().item());error=float(delta.square().sum().item())
        zero=norm==0;relative=0. if zero and error==0 else None if zero else math.sqrt(error/norm)
        rms=math.sqrt(norm/y.numel());policy=POLICY['coordinate_bound']['Y' if label=='Y' else 'dQ_dK_dV']
        bound=policy['reference_absolute_factor']*y.abs()+policy['reference_RMS_factor']*rms
        outside=delta.abs()>bound;violations=int(outside.sum().item());flat=delta.abs().flatten()
        _,indices=flat.topk(min(32,flat.numel()));rows_zero=y.abs().amax(dim=-1)==0
        return dict(passed=relative is not None and relative<=POLICY['relative_L2_max'][label] and violations==0,
            finite=True,whole_reference_zero=zero,relative_L2=relative,reference_RMS=rms,
            maximum_absolute_delta=float(flat.max().item()),coordinate_outliers=violations,
            first32_outlier_flat_indices=outside.flatten().nonzero()[:32].flatten().tolist(),
            largest32_absolute_errors=[dict(flat_index=int(i),reference=float(y.flatten()[i].item()),
                test=float(x.flatten()[i].item()),absolute_delta=float(flat[i].item()),bound=float(bound.flatten()[i].item())) for i in indices.tolist()],
            zero_reference_rows=int(rows_zero.sum().item()),
            changed_zero_reference_rows=int((rows_zero&(x.abs().amax(dim=-1)!=0)).sum().item()))
    control,_=execute(native)
    calibration,_=execute(candidates[None])
    calibration_metrics={label:metrics(label,calibration[label],control[label]) for label in control}
    del calibration
    result=dict(schema='small_global_D512_stock_keysplit_operation_v1',status='native_agreement_held',
        policy=POLICY,deterministic_algorithms=False,TF32=False,reduced_precision_GEMM_reductions=False,
        explicit_None_calibration=calibration_metrics,variants=[],native_default_grid_from_prior_trace=[25,8,1],
        actual_this_screen_grid=None,compiled_registers=None,profiler_used=False,FP32_oracle_rerun=False,
        absolute_reference_qualified=False,operation_numerical_qualified=False,training_quality_qualified=False,
        current32K_performance_qualified=False,useful_MFU=None,whole_training_speedup=None)
    if all(row['passed'] for row in calibration_metrics.values()):
        for split in SPLITS:
            first,_=execute(candidates[split])
            agreement={label:metrics(label,first[label],control[label]) for label in control}
            del first
            result['variants'].append(dict(num_splits_key=split,native_agreement=agreement,timing=None))
    del control
    for variant in result['variants']:
        if not all(row['passed'] for row in variant['native_agreement'].values()):
            continue
        rows=[];stopped=False;candidate=candidates[variant['num_splits_key']]
        for pair,order in enumerate((('native','candidate'),('candidate','native'),('native','candidate'))):
            pair_rows={}
            for family in order:
                tensors,timing=execute(native if family=='native' else candidate,timed=True);del tensors
                row=dict(pair=pair,family=family,**timing);rows.append(row);pair_rows[family]=row
            if pair_rows['candidate']['total_ms']>POLICY['stop_clearly_slower_ratio']*pair_rows['native']['total_ms']:
                stopped=True;break
        medians={family:statistics.median(row['total_ms'] for row in rows if row['family']==family) for family in ('native','candidate')}
        variant['timing']=dict(rows=rows,completed_pairs=len(rows)//2,stopped_clearly_slower=stopped,
            median_total_ms=medians,speedup_provisional=medians['native']/medians['candidate'],
            scope='Same retained8166 BF16 whole FW+inputVJP including identical KV expansion. No profiler/first-use/load/reference; no32K gain or quality qualification.')
    if any(variant['timing'] is not None for variant in result['variants']):
        result['status']='provisional_native_agreement_timing_only'
    result.update(seconds=time.monotonic()-began,peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        repeatability_qualified=False,historical_tokens=query.shape[2],context_limit=32768)
    return result


if __name__=='__main__':
    print('{"default_off":true,"framework_imports":0,"GPU_calls":0}')
