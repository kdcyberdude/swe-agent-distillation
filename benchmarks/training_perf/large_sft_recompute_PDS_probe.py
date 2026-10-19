"""Retained34-case native-byte/FP64 screen versus current high-only P/dS.

Only high P/dS, delta and optional debug P/dS are consumed. Aliased low
outputs are unused, exactly as in the screened single-product caller.
"""
import argparse
from pathlib import Path
from types import SimpleNamespace

try:
    from . import large_sft_persistent_score_delta_probe as parent
    from . import large_sft_recompute_PDS as candidate
except ImportError:
    import large_sft_persistent_score_delta_probe as parent
    import large_sft_recompute_PDS as candidate

base=parent.base
SEAMS=(
    ('        bits = [equal(a,b) for a,b in zip(proposed,(ph,pl,dh,dl,p,ds))]',
     '        assert proposed[0].data_ptr()==proposed[1].data_ptr()\n'
     '        assert proposed[2].data_ptr()==proposed[3].data_ptr()\n'
     '        bits = [equal(proposed[i],expected) for i,expected in ((0,ph),(2,dh),(4,p),(5,ds))]'),
    ('        def control():\n'
     '            delta = current.delta(logits,dp,statistics,start,length)\n'
     '            return current.pack(logits,dp,statistics,delta,start,length,False)\n',
     '        def control():\n'
     '            return current.fused(logits,dp,statistics,start,length,False)\n'),
    ('all_PH_PL_DH_DL_P_DS_bytes_equal=bits','all_PH_DH_P_DS_bytes_equal=bits'),
    ("schema='large_sft_persistent_score_delta_screen_v1'",
     "schema='large_sft_recompute_high_PDS_screen_v1'"),
)


def source():
    original=parent.source();changed=original
    for before,after in SEAMS:
        assert changed.count(before)==1,before
        changed=changed.replace(before,after,1)
    restored=changed
    for before,after in reversed(SEAMS):restored=restored.replace(after,before,1)
    assert restored==original,'All34 native/FP64/dense/zero/tail/finite/outlier checks retained'
    return changed


_scope={**vars(parent.parent),'candidate':SimpleNamespace(bind=candidate.bind,parent=parent.parent.candidate.parent),
    '_current':candidate.parent,'__doc__':__doc__}
exec(compile(source(),__file__+':current_high_control_same_fixed_gates','exec'),_scope)
run=_scope['run']


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run(base.read(args.plan),args.output)
