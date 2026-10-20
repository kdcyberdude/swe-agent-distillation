"""Unchanged common-native forward scoring of exact longer retained adapters."""
import inspect
from types import FunctionType

try:
    from . import large_sft_retained_quality as parent
except ImportError:
    import large_sft_retained_quality as parent

base=parent.base
BEFORE="plan['evaluation_seed'] != 7"
AFTER="type(plan['evaluation_seed']) is not int or plan['evaluation_seed'] not in (7,11)"


def validator_source():
    original=inspect.getsource(parent.validate_plan);assert original.count(BEFORE)==1
    changed=original.replace(BEFORE,AFTER,1);assert changed.replace(AFTER,BEFORE,1)==original
    return changed


namespace=dict(parent.validate_plan.__globals__)
exec(compile(validator_source(),__file__+':same_scorer_both_explicit_matched_seeds','exec'),namespace)
validate_native=namespace['validate_plan']


def validate_plan(plan):
    validate_native(plan)
    assert plan['retained_state']['completed_measured_updates'] in (12,13)
    assert plan['cost']['host_max_ram_gib']==64
    return plan


rank_main=parent.rank_main
main=FunctionType(parent.main.__code__,{**parent.main.__globals__,'validate_plan':validate_plan,'__file__':__file__,'__doc__':__doc__},'main')


if __name__=='__main__':main()
