"""Actually select the byte-screened native norm statistics provider.

The earlier norm pilot selected the existing Triton provider and did not
dispatch this kernel. Require the original True selector and all operation
gates. Bound warm validation by comparing a whole original1024-token chunk,
which changes no native reductions or model arithmetic and avoids millions
of tiny per-token CUDA synchronizations on [1,T,heads,D] norm operands.
This is a short quality-foundation pilot, not a claimed MFU improvement.
"""
import inspect
import textwrap
from types import FunctionType

try:
    from . import large_sft_native_norm_stats_run as parent
except ImportError:
    import large_sft_native_norm_stats_run as parent

base=parent.base


def warm_statistics(torch,x,g,w,r,dr):
    # At most1024*32*512 represented values; keep the same row-local native
    # FP32 temporaries/reductions used by the independent operation control.
    assert x.shape==g.shape and x.shape[0]==1 and x.shape[1]<=1024
    part=x.float();gradient=(g*w).float() if w is not None else g.float()
    nr=torch.rsqrt(part.square().mean(-1,keepdim=True)+1e-6)
    nd=(gradient*part).sum(-1,keepdim=True)
    assert torch.equal(nr.view(torch.int32),r.view(torch.int32)),'Warm native norm R bytes differ'
    assert torch.equal(nd.view(torch.int32),dr.view(torch.int32)),'Warm native norm dr bytes differ'
    return part.numel()//part.shape[-1]


def scope_source():
    original=textwrap.dedent(inspect.getsource(parent.scoped.__wrapped__))
    begin=original.index('                # One head at a time bounds')
    end=original.index("                row['warm_statistics_calls_checked']+=1\n",begin)
    before=original[begin:end]
    after="                row['warm_rows_checked']+=_warm_statistics(torch,x,g,w,r,dr)\n"
    assert before.count('for head in range(values.shape[1])')==1
    changed=original.replace(before,after,1)
    assert changed.replace(after,before,1)==original
    return changed


_scope={**vars(parent),'_warm_statistics':warm_statistics}
exec(compile(scope_source(),__file__+':warm_oracle_batch_inverse','exec'),_scope)
scoped=_scope['scoped']
rank_main=FunctionType(parent.rank_main.__code__,{**vars(parent),'scoped':scoped},'rank_main')


if __name__=='__main__':
    group2=parent.parent.paired.group1.group2
    main=FunctionType(group2.main.__code__,{**vars(group2),'rank_main':rank_main,
        'validate_plan':parent.validate_plan,'__file__':__file__},'main')
    main()
