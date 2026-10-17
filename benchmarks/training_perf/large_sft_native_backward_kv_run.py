"""Two-update identity pilot of composed native backward/packing/KV fusions."""
from types import FunctionType

try:
    from . import large_sft_native_fusion_run as parent
    from . import large_sft_native_backward_kv_attention as delta
except ImportError:
    import large_sft_native_fusion_run as parent
    import large_sft_native_backward_kv_attention as delta

factory = FunctionType(parent.factory.__code__,{**vars(parent),'delta':delta},'factory')
make_run = FunctionType(parent.make_run.__code__,{**vars(parent),'factory':factory},'make_run',parent.make_run.__defaults__)
rank_main = FunctionType(parent.rank_main.__code__,{**vars(parent),'make_run':make_run},'rank_main')


def validate_plan(plan):
    parent.validate_plan(plan)
    assert plan['native_backward_softmax_and_KV_epilogue'] is True
    assert sum('-backward-kv-delta-full-L5-' in label for label in plan['native_fusion_required_closed_operation_jobs']) == 2
    return plan


if __name__ == '__main__':
    group2 = parent.parent.parent.group2
    main = FunctionType(group2.main.__code__,{**vars(group2),'rank_main':rank_main,
        'validate_plan':validate_plan,'__file__':__file__},'main')
    main()
