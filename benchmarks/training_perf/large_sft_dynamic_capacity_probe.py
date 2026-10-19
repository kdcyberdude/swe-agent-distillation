"""Retain bounded-codec proofs while checking runtime-capacity compilation.

Every word/overflow gate is unchanged. Native records remain unchanged after
compile-only warmup; three represented sizes must retain exactly three pack
variants through balanced measurement despite differing record capacities.
"""
import argparse
import inspect
import json
from pathlib import Path

try:
    from . import large_sft_bounded_lossless_probe as parent
    from . import large_sft_dynamic_capacity_lossless as candidate
except ImportError:
    import large_sft_bounded_lossless_probe as parent
    import large_sft_dynamic_capacity_lossless as candidate

SEAMS=(
    ("schema='large_sft_bounded_lossless_rank_v1'","schema='large_sft_dynamic_capacity_lossless_rank_v1'"),
    ('            version=value._version;old,metadata=native.encode(torch,value)\n',
     '            version=value._version;old,metadata=native.encode(torch,value)\n'
     '            native_before=old.clone()\n'
     "            candidate.prepare(torch,value,old,plan['capacities'][index])\n"
     "            assert torch.equal(old,native_before),'Compile-only warmup changed native storage'\n"
     '            del native_before\n'),
    ("        for arm in ('native','bounded'):batch(arm,True)\n",
     "        for arm in ('native','bounded'):batch(arm,True)\n"
     "        report['pack_variants_after_warm']=candidate.variants(torch)\n"
     "        assert report['pack_variants_after_warm']==3,'Expected shape-only pack compilation'\n"),
    ('        del values\n',
     "        report['pack_variants_after_measured']=candidate.variants(torch)\n"
     "        assert report['pack_variants_after_measured']==report['pack_variants_after_warm']==3\n"
     "        report['distinct_actual_record_capacities']=len(set(plan['capacities']))\n"
     "        report['runtime_capacity_shape_only_compilation_verified']=True\n"
     '        del values\n'),
)


def source():
    original=inspect.getsource(parent.run);changed=original
    for before,after in SEAMS:
        assert changed.count(before)==1,before;changed=changed.replace(before,after,1)
    inverse=changed
    for before,after in reversed(SEAMS):inverse=inverse.replace(after,before,1)
    assert inverse==original,'Original word/canary/overflow/actual-tail/memory/timing gates retained'
    return changed


def validate_plan(plan):
    assert plan['runtime_capacity'] is True and plan['warm_compile_before_measured'] is True
    return parent.validate_plan(plan)


_scope={**vars(parent),'candidate':candidate,'validate_plan':validate_plan,'__doc__':__doc__}
exec(compile(source(),__file__+':runtime_capacity_original_gates','exec'),_scope)
run=_scope['run']


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run(json.loads(args.plan.read_text()),args.output)
