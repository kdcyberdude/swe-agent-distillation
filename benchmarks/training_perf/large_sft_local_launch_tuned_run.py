"""Two-update combined local-attention pilot with exhaustive warm bit checks."""
from types import FunctionType,SimpleNamespace
import os

try:
    from . import large_sft_local_batched_forward_run as parent
    from . import large_sft_local_launch_tuned as local
    from . import large_sft_local_qk_batch as qk
except ImportError:
    import large_sft_local_batched_forward_run as parent
    import large_sft_local_launch_tuned as local
    import large_sft_local_qk_batch as qk

base = parent.base
REPORTS = []


def factory(plan):
    composed = parent.parent.parent.composed
    fusion = composed.parent
    def create(torch,*,enabled=False):
        core = local.create(torch,enabled=enabled)
        control = qk.current.create(torch,enabled=True)
        native_forward,native_vjp = core.forward,core.vjp
        stats = dict(local_forward_calls=0,global_forward_calls=0,local_VJP_calls=0,
            warm_forward_calls_checked=0,warm_VJP_calls_checked=0,
            warm_forward_elements_checked=0,warm_VJP_elements_checked=0,
            local_launches=core.local_launches)
        REPORTS.append(stats)
        def same(left,right):
            assert torch.equal(left.view(torch.int16),right.view(torch.int16)), 'Warm actual local attention bytes differ'
        def forward(q,k,v,window):
            result = native_forward(q,k,v,window)
            stats['local_forward_calls' if window == 1024 else 'global_forward_calls'] += 1
            if window == 1024 and len(parent.parent.cache.REPORTS) == 1:
                same(result,control.forward(q,k,v,window))
                stats['warm_forward_calls_checked'] += 1
                stats['warm_forward_elements_checked'] += result.numel()
            return result
        def vjp(q,k,v,go,window):
            result = native_vjp(q,k,v,go,window)
            if window == 1024:
                stats['local_VJP_calls'] += 1
                if len(parent.parent.cache.REPORTS) == 1:
                    expected = control.vjp(q,k,v,go,window)
                    for actual,reference in zip(result,expected):same(actual,reference)
                    stats['warm_VJP_calls_checked'] += 1
                    stats['warm_VJP_elements_checked'] += sum(x.numel() for x in result)
            return result
        core.forward,core.vjp = forward,vjp
        return core
    function = FunctionType(fusion.factory.__code__,{**vars(fusion),'delta':composed.delta,
        'forward':SimpleNamespace(create=create)},'factory',fusion.factory.__defaults__)
    return parent.parent.cache.wrap_provider(function(plan))


make_run = FunctionType(parent.make_run.__code__,{**vars(parent),'factory':factory},'make_run',parent.make_run.__defaults__)


def rank_main(plan,output):
    function = FunctionType(parent.parent.rank_main.__code__,{**vars(parent.parent),'make_run':make_run},'rank_main')
    try:
        result = function(plan,output)
        assert len(REPORTS) == 1
        row = REPORTS[0]
        assert (row['local_forward_calls'],row['global_forward_calls'],row['local_VJP_calls']) == (200,40,150)
        assert row['warm_forward_calls_checked'] == 100 and row['warm_VJP_calls_checked'] == 50
        return result
    finally:base.write(output/f'rank{os.environ["LOCAL_RANK"]}.local-launch-tuned.json',REPORTS)


def validate_plan(plan):
    parent.parent.validate_plan(plan)
    record = plan['local_launch_tuned_operation_admission']
    assert base.sha(record['path']) == record['sha256']
    admission = base.read(record['path'])
    assert admission['admitted'] and admission['all_full_QK_forward_bytes_equal']
    assert admission['all_selected_statistic_and_VJP_bytes_equal']
    for module in (local,qk):
        path = os.path.abspath(module.__file__)
        assert admission['implementation_source_sha256'][path] == plan['source_sha256'][path] == base.sha(path)
    assert plan['all_actual_warm_local_forward_and_VJP_bit_checks'] is True
    return plan


if __name__ == '__main__':
    group2 = parent.parent.parent.group1.group2
    main = FunctionType(group2.main.__code__,{**vars(group2),'rank_main':rank_main,
        'validate_plan':validate_plan,'__file__':__file__},'main')
    main()
