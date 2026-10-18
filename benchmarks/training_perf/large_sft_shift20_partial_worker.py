"""Shifted-range root/partial-cache worker with one restored cache site.

Reuse native operation and immutable setup code. Scope cache13 on GPU0 or
cache24 on GPU3; native independent controls own the same shifted ranges.
The caller supplies the qualified root/codec binding and strict quota.
"""
from contextlib import contextmanager
from types import FunctionType

try:
    from . import large_sft_shift20_native_stage as parent
except ImportError:
    import large_sft_shift20_native_stage as parent

base=parent.base
stage=parent.stage
SITES={0:13,3:24}
NATIVE={0:[14,15,16,18,19],3:[25,26,27,28]}
PARTIAL={0:[13,14,15,16,18,19],3:[24,25,26,27,28]}


def validate_plan(plan):
    assert plan['shift20_partial_cache_candidate'] is True and plan['shift_local20_to_GPU0_native_control'] is False
    parent.validate_plan({**plan,'shift_local20_to_GPU0_native_control':True})
    assert plan['partial_GPU_MLP']==PARTIAL[plan['physical_gpu']]
    return plan


@contextmanager
def selection(plan):
    card=plan['physical_gpu'];indices=plan['selected_layer_indices']
    original=stage.pipeline.GPU_MLP
    assert sorted(set(original)&set(indices))==NATIVE[card]
    changed=tuple(sorted(set(original)|{SITES[card]}))
    proof=dict(added_cache_site=SITES[card],before=list(original),during=list(changed),restored=False)
    stage.pipeline.GPU_MLP=changed
    try:yield proof
    finally:
        assert stage.pipeline.GPU_MLP is changed
        stage.pipeline.GPU_MLP=original
        proof['restored']=True


native_run=FunctionType(parent.run.__code__,{**parent.run.__globals__,'validate_plan':validate_plan,'__doc__':__doc__},
    parent.run.__name__,parent.run.__defaults__,parent.run.__closure__)


def run(plan,output):
    proof={}
    try:
        with selection(validate_plan(plan)) as proof:native_run(plan,output)
    finally:
        path=output/'result.json'
        if path.exists():
            report=base.read(path)
            report.update(shifted_local_layer20_native_control=False,shift20_partial_cache_candidate=True,
                shift20_cache_site_selection=proof,scope=__doc__)
            base.write(path,report)
