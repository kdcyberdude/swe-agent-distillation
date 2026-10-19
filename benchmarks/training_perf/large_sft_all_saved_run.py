"""Exact CPU root boundaries with all four decoder graphs retained per group."""
from types import FunctionType

try:
    from . import large_sft_activation_run as parent
except ImportError:
    import large_sft_activation_run as parent


def validate_plan(plan):
    parent.validate_plan({**plan,'saved_decoders_per_group':
        {str(i):4 if i in (0,1,5) else 3 for i in range(6)}})
    assert plan['saved_decoders_per_group']=={str(i):4 for i in range(6)}
    return plan


if __name__=='__main__':
    main=FunctionType(parent.main.__code__,{**vars(parent),'validate_plan':validate_plan,
        '__file__':__file__},'main')
    main()
