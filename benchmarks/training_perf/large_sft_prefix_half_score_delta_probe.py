"""Fixed first32-key precision split; unchanged original-operand FP64 gates."""
import argparse
import inspect
from pathlib import Path
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_half_score_delta_probe as parent
    from . import large_sft_prefix_half_score_delta as prefix
except ImportError:
    import large_sft_half_score_delta_probe as parent
    import large_sft_prefix_half_score_delta as prefix

base=parent.base


def operation_source():
    original=inspect.getsource(parent.operations)
    begin=original.index('                    shift = candidate.derivative_shift(torch,dp)\n')
    end=original.index('                versions = ',begin)
    before=original[begin:end]
    after='''                    shift = candidate.derivative_shift(torch,dp)
                    result = backend.fused(scores,dp,stats,shift,start,length,debug)
                    if debug:
                        p,ds = result[5:7]
                        expected = []
                        for value in (p,ds):
                            value = value.reshape(-1,end)[:,:32]
                            high = value.to(torch.bfloat16)
                            expected.extend((high,(value-high.float()).to(torch.bfloat16)))
                        bits = [torch.equal(a.view(torch.int16),b.view(torch.int16))
                            for a,b in zip(result[7:],expected)]
                        _prefix_checks.append(bits)
                        assert all(bits), 'First32-key native dual-BF16 pack bytes differ'
                    return _prefix.products(torch,result,query,key,incoming,shift),(result[0],result[5],result[6])
'''
    seams=[(before,after),
        ("for kind in ('actual','dense','zero'):","for kind in ('dense','actual','zero'):"),
        ("schema='large_sft_half_score_delta_operation_v1'","schema='large_sft_prefix_half_score_delta_operation_v1'"),
        ('                    comparisons=[],passed=False)',
         '                    all4_native_prefix_pack_bytes=_prefix_checks[-1],comparisons=[],passed=False)')]
    changed=original
    for before,after in seams:
        assert changed.count(before)==1
        changed=changed.replace(before,after,1)
    inverse=changed
    for before,after in reversed(seams):inverse=inverse.replace(after,before,1)
    assert inverse==original, 'Original FP64/native control/timing and failed-candidate gates unchanged'
    return changed


def operations(*args):
    proxy=SimpleNamespace(**{**vars(prefix.parent),'bind':prefix.bind})
    assert proxy.parent is prefix.parent.parent, 'Control remains current persistent dual-BF16 PDS'
    namespace={**vars(parent),'candidate':proxy,'_prefix':prefix,'_prefix_checks':[]}
    exec(compile(operation_source(),__file__+':prefix_inverse','exec'),namespace)
    return namespace['operations'](*args)


def run(plan,output):
    function=FunctionType(parent.run.__code__,{**vars(parent),'operations':operations},'run')
    return function(plan,output)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run(base.read(args.plan),args.output)
