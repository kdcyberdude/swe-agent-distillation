"""Default-off diagnostic-only actual-mask selected-row FP32 reference; no production offload."""
import math

TOLS=dict(selected_FW_relative_L2=.01,maximum_absolute_error_over_reference_RMS=.25,LSE_absolute_error=.005)

def reference_selected(torch,q,k,v,mask,rows):
    # FP32 grouped oracle with score storage only for selected query rows.
    # No full QxK scores, KVrepeat8, GPUFP64 or bulk CPU payload copies.
    batch,heads,_,dims=q.shape;keys=k.shape[2]
    indices=torch.tensor(rows,device=q.device,dtype=torch.int64)
    out=torch.empty((batch,heads,len(rows),dims),device=q.device,dtype=torch.float32)
    lse=torch.empty((batch,heads,len(rows)),device=q.device,dtype=torch.float32)
    for b in range(batch):
        allowed=mask[b,0].index_select(0,indices)
        for group in range(4):
            qf=q[b,group*8:(group+1)*8].index_select(1,indices).float()
            scores=torch.empty((8,len(rows),keys),device=q.device,dtype=torch.float32)
            for start in range(0,keys,1024):
                end=min(start+1024,keys)
                scores[:,:,start:end]=qf@k[b,group,start:end].float().transpose(0,1)
            scores=scores.masked_fill(~allowed[None],float('-inf'))
            valid=allowed.any(-1)
            safe=torch.where(valid[None,:,None],scores,torch.zeros_like(scores))
            probabilities=torch.where(valid[None,:,None],safe.softmax(-1),torch.zeros_like(scores))
            acc=torch.zeros((8,len(rows),dims),device=q.device,dtype=torch.float32)
            for start in range(0,keys,1024):
                end=min(start+1024,keys)
                acc+=probabilities[:,:,start:end]@v[b,group,start:end].float()
            out[b,group*8:(group+1)*8]=acc
            lse[b,group*8:(group+1)*8]=torch.logsumexp(scores,dim=-1)
    return out,lse


def verify_selected(torch,q,k,v,mask,output,lse):
    assert not torch.is_grad_enabled() and q.device==k.device==v.device==mask.device==output.device==lse.device
    B,H,Q,D=q.shape
    assert B==2 and H==32 and D==512 and tuple(mask.shape)==(B,1,Q,k.shape[2])
    rows=sorted(set(x for x in (0,15,16,511,1023,16384,Q-1) if 0<=x<Q))
    prior=torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32=False
        reference,Lref=reference_selected(torch,q,k,v,mask,rows)
    finally:
        torch.backends.cuda.matmul.allow_tf32=prior
    indices=torch.tensor(rows,device=q.device,dtype=torch.int64)
    # Diagnostic-only small selected-row transfers, never long QKV/mask offload.
    actual=output.index_select(2,indices).detach().to(device='cpu',dtype=torch.float64)
    high=reference.detach().to(device='cpu',dtype=torch.float64)
    actual_L=lse.index_select(2,indices).detach().to(device='cpu',dtype=torch.float64)
    high_L=Lref.detach().to(device='cpu',dtype=torch.float64)
    valid=torch.isfinite(high_L)
    finite=bool(torch.isfinite(actual).all() and torch.isfinite(high).all())
    result=dict(passed=False,query_rows=rows,tolerances=TOLS,finite=finite,
        relative_L2=None,normalized_quantiles=[None]*5,LSE_maximum_error=None,
        empty_head_rows=int((~valid).sum()),all_masked_output_exact_zero=False,all_masked_LSE_negative_infinity=False,
        diagnostic_selected_reference=True,full_output_finiteness=None,
        scope='Actual represented model QKV and original full boolean mask; selected rows only, FP32 grouped oracle/TF32False with paid empty-row extension. Extra diagnostic synchronization and small row copies; no timing/whole-model numerical or training-quality qualification.')
    if not finite:return result
    delta=actual-high;rms=high.square().mean().sqrt().item();scaled=delta.abs().flatten()/max(rms,1e-30)
    result['relative_L2']=delta.norm().item()/max(high.norm().item(),1e-30)
    result['normalized_quantiles']=torch.quantile(scaled,torch.tensor([.5,.9,.99,.999,1.],dtype=scaled.dtype)).tolist()
    result['all_masked_output_exact_zero']=bool((actual[~valid]==0).all())
    result['all_masked_LSE_negative_infinity']=bool(torch.isneginf(actual_L[~valid]).all())
    Lerror=(actual_L[valid]-high_L[valid]).abs().max().item() if bool(valid.any()) else 0.0
    result['LSE_maximum_error']=Lerror if math.isfinite(Lerror) else None
    result['passed']=(result['relative_L2']<=TOLS['selected_FW_relative_L2']
        and result['normalized_quantiles'][-1]<=TOLS['maximum_absolute_error_over_reference_RMS']
        and result['LSE_maximum_error'] is not None and result['LSE_maximum_error']<=TOLS['LSE_absolute_error']
        and result['all_masked_output_exact_zero'] and result['all_masked_LSE_negative_infinity'])
    return result


if __name__=='__main__':
    print('{"default_off":true,"framework_imports":0,"GPU_calls":0}')
