"""Bounded native-statistics/joint P-dS cache pilot on the34.78% control."""
import inspect
import os
from types import FunctionType

try:
    from . import large_sft_local_launch_tuned_run as parent
    from . import large_sft_score_delta_attention as attention
except ImportError:
    import large_sft_local_launch_tuned_run as parent
    import large_sft_score_delta_attention as attention

base = parent.base


def factory(plan):
    original = inspect.getsource(parent.factory)
    before = "'delta':composed.delta,"
    after = "'delta':attention,"
    assert original.count(before) == 1
    changed = original.replace(before,after)
    assert changed.replace(after,before) == original
    namespace = {**vars(parent),'local':attention,'attention':attention}
    exec(compile(changed,__file__+':provider_inverse','exec'),namespace)
    return namespace['factory'](plan)


make_run = FunctionType(parent.make_run.__code__,{**parent.make_run.__globals__,'factory':factory},'make_run')


def rank_main(plan,output):
    function = FunctionType(parent.rank_main.__code__,{**vars(parent),'make_run':make_run},'rank_main')
    try:
        result = function(plan,output)
        attention.finish()
        return result
    finally:base.write(output/f'rank{os.environ["LOCAL_RANK"]}.score-delta-cache.json',attention.reports())


def validate_plan(plan):
    parent.validate_plan(plan)
    record = plan['score_delta_PDS_operation_admission']
    assert base.sha(record['path']) == record['sha256']
    admission = base.read(record['path'])
    assert admission['admitted'] and admission['all68_native_bytes_and_FP64_cases_passed']
    assert min(admission['minimum_pipeline_speedup_by_card'].values()) > 1.2
    assert plan['warm_global_forward_and_joint_pack_byte_checks'] is True
    assert plan['softmax_statistics_per_rank_limit_bytes'] == 54*2**20
    for module in (attention.fused,attention.ownership):
        path = os.path.abspath(module.__file__)
        assert admission['source_sha256'][path] == plan['source_sha256'][path] == base.sha(path)
    return plan


if __name__ == '__main__':
    group2 = parent.parent.parent.parent.group1.group2
    main = FunctionType(group2.main.__code__,{**vars(group2),'rank_main':rank_main,
        'validate_plan':validate_plan,'__file__':__file__},'main')
    main()
