"""Bounded numerical/performance pilot of batched local attention forward."""
from types import FunctionType,SimpleNamespace
import os

try:
    from . import large_sft_async_cache_run as parent
    from . import large_sft_local_batched_forward as local
except ImportError:
    import large_sft_async_cache_run as parent
    import large_sft_local_batched_forward as local

base = parent.base
REPORTS = []


def factory(plan):
    composed = parent.parent.composed
    fusion = composed.parent
    def create(torch,*,enabled=False):
        core = local.create(torch,enabled=enabled)
        original = core.forward
        row = dict(local_forward_calls=0,global_forward_calls=0)
        REPORTS.append(row)
        def forward(q,k,v,window):
            row['local_forward_calls' if window == 1024 else 'global_forward_calls'] += 1
            return original(q,k,v,window)
        core.forward = forward
        return core
    function = FunctionType(fusion.factory.__code__,{**vars(fusion),'delta':composed.delta,
        'forward':SimpleNamespace(create=create)},'factory',fusion.factory.__defaults__)
    return parent.cache.wrap_provider(function(plan))


def make_run(*args):
    function = FunctionType(parent.make_run.__code__,{**vars(parent),'factory':factory},
        'make_run',parent.make_run.__defaults__)
    return function(*args)


def rank_main(plan,output):
    function = FunctionType(parent.rank_main.__code__,{**vars(parent),'make_run':make_run},'rank_main')
    try:
        result = function(plan,output)
        assert REPORTS == [dict(local_forward_calls=200,global_forward_calls=40)]
        return result
    finally:base.write(output/f'rank{os.environ["LOCAL_RANK"]}.local-batched-forward.json',REPORTS)


def validate_plan(plan):
    parent.validate_plan(plan)
    assert plan['local_KV_batch4_native_warp_forward'] is True
    records = plan['local_batch4_closed_operations']
    assert len(records) == 2
    cards = set()
    for record in records:
        assert base.sha(record['path']) == record['sha256'] and base.sha(record['receipt_path']) == record['receipt_sha256']
        screen = base.read(record['path'])
        receipt = base.read(record['receipt_path'])
        assert receipt['exit_code'] == 0 and receipt['reason'] == 'completed' and not receipt['timed_out']
        assert screen['passed'] and screen['complete'] and screen['forward_speedup'] > 1.1
        assert screen['all_forward_coordinates_FP64_checked'] == 32212*32*256
        assert sum(r['length'] for r in screen['accuracy_chunks']) == 32212
        assert all(r['passed'] for r in screen['accuracy_chunks'])
        assert all(screen['full_VJP_BF16_bytes_equal'])
        source = os.path.abspath(local.__file__)
        assert screen['source_sha256'][source] == plan['source_sha256'][source] == base.sha(source)
        cards.add(screen['physical_gpu'])
    assert cards == {2,5}
    reference = plan['local_batch4_control']
    assert base.sha(reference['path']) == reference['sha256']
    control = base.read(reference['path'])
    assert control['all_state_tensor_bytes_equal_control'] and control['total_state_tensors'] == 5280
    return plan


if __name__ == '__main__':
    group2 = parent.parent.group1.group2
    main = FunctionType(group2.main.__code__,{**vars(group2),'rank_main':rank_main,
        'validate_plan':validate_plan,'__file__':__file__},'main')
    main()
