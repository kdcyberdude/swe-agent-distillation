"""One retained local attention case; FP32 accuracy precedes three timing pairs."""
import math
import statistics
import time

operation = __import__('baseline32k-small-sft-window-attention-operation-v1')
POLICY = dict(relative_L2_max={'Y':.01,'dQ':.02,'dK':.02,'dV':.02},
    coordinate_bound={'Y':dict(reference_absolute_factor=.03125,reference_RMS_factor=.00390625),
        'dQ_dK_dV':dict(reference_absolute_factor=.0625,reference_RMS_factor=.0078125)},
    finite_required=True,whole_zero_reference_requires_whole_zero=True,
    observed_zero_reference_rows='Diagnostic under coordinate/RMS and L2 bounds; no structural-zero evidence inferred',maximum_timing_pairs=3,
    stop_clearly_slower_ratio=1.25,reference_query_tile=128,
    reference_precision='FP32 represented-BF16 inputs and incoming; no TF32 or reduced-precision GEMM reductions',
    qualification='Operation diagnostic bounds, not training-quality tolerances')
LIMITS = dict(worker_seconds=90,controller_seconds=110,queue_seconds=120,
    worker_RAM_bytes=4*2**30,GPU_bytes=8*2**30,output_bytes=256*2**20)


def run(torch, query, key, value, incoming, mask, *, enabled=False):
    if enabled is not True:
        raise ValueError('Explicit actual operation screen required')
    from torch.nn.attention import sdpa_kernel, SDPBackend
    candidate = operation.create(torch,enabled=True)
    tokens = query.shape[2]
    if mask.shape != (1,1,tokens,tokens) or mask.dtype != torch.bfloat16:
        raise ValueError('Original retained additive BF16 mask geometry')
    began=time.monotonic(); counts=dict(allowed=0,masked_finite_min=0,masked_negative_infinity=0)
    # Check every stored mask entry, without allocating another full T-square.
    keys=torch.arange(tokens,device=query.device)[None,:]
    for start in range(0,tokens,POLICY['reference_query_tile']):
        end=min(start+POLICY['reference_query_tile'],tokens)
        positions=torch.arange(start,end,device=query.device)[:,None]
        allowed=(keys <= positions) & (keys > positions-512)
        block=mask[0,0,start:end]
        finite_min=block == torch.finfo(torch.bfloat16).min
        negative_infinity=torch.isneginf(block)
        if not bool(torch.all(torch.where(allowed,block == 0,finite_min | negative_infinity)).item()):
            raise ValueError('Retained mask differs from unpadded causal512; do not ignore arbitrary masks')
        counts['allowed']+=int(allowed.sum().item())
        counts['masked_finite_min']+=int((~allowed & finite_min).sum().item())
        counts['masked_negative_infinity']+=int((~allowed & negative_infinity).sum().item())

    def repeat(tensor):
        batch,heads,length,dimension=tensor.shape
        return tensor[:,:,None,:,:].expand(batch,heads,8,length,dimension).reshape(batch,heads*8,length,dimension)
    def native(q,k,v):
        with sdpa_kernel(backends=[SDPBackend.EFFICIENT_ATTENTION]):
            return torch.nn.functional.scaled_dot_product_attention(q,repeat(k),repeat(v),
                attn_mask=mask,dropout_p=0.0,is_causal=False,scale=1.0).transpose(1,2).contiguous()
    def reference(q,k,v):
        k,v=repeat(k),repeat(v);parts=[]
        for start in range(0,tokens,POLICY['reference_query_tile']):
            end=min(start+POLICY['reference_query_tile'],tokens);lo=max(0,start-511)
            qs=torch.arange(start,end,device=q.device)[:,None]
            ks=torch.arange(lo,end,device=q.device)[None,:]
            scores=q[:,:,start:end] @ k[:,:,lo:end].transpose(-1,-2)
            scores=scores.masked_fill(~((ks<=qs)&(ks>qs-512)),float('-inf'))
            parts.append((scores.softmax(dim=-1) @ v[:,:,lo:end]).transpose(1,2))
        return torch.cat(parts,dim=1)
    def execute(function, *, fp32=False, timed=False):
        operands=tuple(t.detach().float().requires_grad_(True) if fp32
            else t.detach().requires_grad_(True) for t in (query,key,value))
        gradient=incoming.float() if fp32 else incoming
        if timed:
            start,middle,end=(torch.cuda.Event(enable_timing=True) for _ in range(3));start.record()
        y=function(*operands)
        if timed:middle.record()
        gradients=torch.autograd.grad(y,operands,gradient)
        if timed:
            end.record();end.synchronize()
            timing=dict(forward_ms=start.elapsed_time(middle),backward_ms=middle.elapsed_time(end),total_ms=start.elapsed_time(end))
        else:timing=None
        return dict(zip(('Y','dQ','dK','dV'),(y.detach(),*(g.detach() for g in gradients)))),timing
    def metrics(label,test,ref):
        finite=bool(torch.isfinite(test).all().item() and torch.isfinite(ref).all().item())
        if not finite:
            return dict(passed=False,finite=False,relative_L2=None,coordinate_outliers=None)
        x,y=test.float(),ref.float();delta=x-y;norm=float(y.square().sum().item())
        error=float(delta.square().sum().item());zero=norm==0
        relative=0.0 if zero and error==0 else None if zero else math.sqrt(error/norm)
        rms=math.sqrt(norm/y.numel());p=POLICY['coordinate_bound']['Y' if label=='Y' else 'dQ_dK_dV']
        bound=p['reference_absolute_factor']*y.abs()+p['reference_RMS_factor']*rms
        outside=delta.abs()>bound
        rows_zero=(y.abs().amax(dim=-1)==0)
        changed_zero_rows=int((rows_zero & (x.abs().amax(dim=-1)!=0)).sum().item())
        violations=int(outside.sum().item());flat=delta.abs().flatten()
        _,indices=flat.topk(min(32,flat.numel()))
        largest=[dict(flat_index=int(i),reference=float(y.flatten()[i].item()),test=float(x.flatten()[i].item()),
            absolute_delta=float(flat[i].item()),bound=float(bound.flatten()[i].item())) for i in indices.tolist()]
        first=outside.flatten().nonzero()[:32].flatten().tolist()
        return dict(passed=relative is not None and relative<=POLICY['relative_L2_max'][label]
            and violations==0,finite=True,whole_reference_zero=zero,
            relative_L2=relative,maximum_absolute_delta=float(flat.max().item()),reference_RMS=rms,
            coordinate_outliers=violations,first32_outlier_flat_indices=first,largest32_absolute_errors=largest,
            zero_reference_rows=int(rows_zero.sum().item()),changed_zero_reference_rows=changed_zero_rows)

    # One independent FP32 reference and one run of each implementation.
    oracle,_=execute(reference,fp32=True);control,_=execute(native);window,_=execute(candidate)
    comparisons={name:{label:metrics(label,tensors[label],oracle[label]) for label in oracle}
        for name,tensors in (('native',control),('window',window))}
    direct_delta={label:metrics(label,window[label],control[label]) for label in control}
    accuracy=all(row['passed'] for family in comparisons.values() for row in family.values())
    del oracle,control,window
    result=dict(schema='baseline32k_small_native_window_operation_result_v1',status='accuracy_held',
        numerical_diagnostic_pass=accuracy,policy=POLICY,mask_validation=counts,
        comparisons_to_FP32=comparisons,candidate_native_deltas=direct_delta,
        historical_tokens=tokens,context_limit=32768,profile_or_JIT=False,
        actual_tensor_core_instructions=None,whole_training_speedup=None,useful_MFU=None,
        operation_numerical_qualified=accuracy,training_quality_qualified=False,
        current32K_performance_qualified=False,broader_quality_qualified=False,timing=None)
    if accuracy:
        # First-use/reference calls above are excluded. Pair order is fixed.
        rows=[];stopped=False
        for pair,order in enumerate((('native','window'),('window','native'),('native','window'))):
            pair_rows={}
            for family in order:
                tensors,timing=execute(native if family=='native' else candidate,timed=True)
                del tensors
                row=dict(pair=pair,family=family,**timing);rows.append(row);pair_rows[family]=row
            if pair_rows['window']['total_ms'] > POLICY['stop_clearly_slower_ratio']*pair_rows['native']['total_ms']:
                stopped=True;break
        medians={family:statistics.median(row['total_ms'] for row in rows if row['family']==family)
                 for family in ('native','window')}
        result.update(status='stop_clearly_slower' if stopped else 'provisional_operation_screen_pass',
            timing=dict(rows=rows,completed_pairs=len(rows)//2,stopped_clearly_slower=stopped,
                median_total_ms=medians,speedup_provisional=medians['native']/medians['window'],
                scope='Same8166 real represented inputs, native/window wholeFW+inputVJP including identical KV expansion; excludes load/reference/first-use. Not matching32K training.'))
    result.update(seconds=time.monotonic()-began,peak_reserved_bytes=torch.cuda.max_memory_reserved())
    return result
