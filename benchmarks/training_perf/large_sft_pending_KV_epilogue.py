"""Accumulate single-BF16 global KV products into the native FP32 pending bank.

Keep query256 visitation, represented operands, forward/statistics and buffer
lifetimes. This operation candidate needs numerical and cost admission.
"""
try:
    from . import large_sft_single_bf16_high_frame as parent
    from . import large_sft_global_token_stream as traversal
except ImportError:
    import large_sft_single_bf16_high_frame as parent
    import large_sft_global_token_stream as traversal


BEFORE='''            groupk = product(dh.reshape(batch, groups * length, nkeys).transpose(1, 2),
                             dl.reshape(batch, groups * length, nkeys).transpose(1, 2), gq)
            groupv = product(ph.reshape(batch, groups * length, nkeys).transpose(1, 2),
                             pl.reshape(batch, groups * length, nkeys).transpose(1, 2), go)
            workk[first:last].add_(groupk)
            workv[first:last].add_(groupv)'''
AFTER='''            _accumulate(torch,workk[first:last],dh.reshape(batch, groups * length, nkeys).transpose(1, 2),gq)
            _accumulate(torch,workv[first:last],ph.reshape(batch, groups * length, nkeys).transpose(1, 2),go)
            count(phase + "_mm",2)
            count("FP32_output_mm",2)
            count("BF16_input_mm",2)'''


def source():
    original=traversal.transform(parent.single_frame.transform(parent._scope['current'].source()))
    assert original.count(BEFORE)==1
    changed=original.replace(BEFORE,AFTER,1)
    tail='qpart, ph, pl, groupk, groupv';assert changed.count(tail)==1
    changed=changed.replace(tail,'qpart, ph, pl',1)
    assert changed.replace('qpart, ph, pl\n','qpart, ph, pl, groupk, groupv\n',1).replace(AFTER,BEFORE,1)==original
    return changed


def accumulate(torch,destination,left,right):
    assert destination.dtype==torch.float32 and left.dtype==right.dtype==torch.bfloat16
    assert destination.ndim==left.ndim==right.ndim==3
    assert destination.shape==(left.shape[0],left.shape[1],right.shape[2])
    return torch.baddbmm(destination,left,right,beta=1,alpha=1,out_dtype=torch.float32,out=destination)


def provider(layer,torch,total,device):
    core,frame=parent.provider(layer,torch,total,device)
    scope={**frame.backward_operation.__globals__,'_accumulate':accumulate}
    exec(compile(source(),__file__+':pending_KV_beta1','exec'),scope)
    frame.backward_operation=scope['_compute']
    return core,frame
