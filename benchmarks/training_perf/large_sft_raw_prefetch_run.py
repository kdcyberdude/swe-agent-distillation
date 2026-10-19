"""Bounded model pilot of raw-slot prefetch on the exact asynchronous control."""
from contextlib import contextmanager
from types import FunctionType,SimpleNamespace
import os

try:
    from . import large_sft_async_cache_run as parent
    from . import large_sft_raw_prefetch as prefetch
except ImportError:
    import large_sft_async_cache_run as parent
    import large_sft_raw_prefetch as prefetch

base = parent.base


def make_run(*args):
    original = parent.cache.binding
    @contextmanager
    def binding(policy,weights,plan):
        with original(policy,weights,plan) as stats:
            with prefetch.scope(weights.backend.owner.torch,weights):yield stats
    cache = SimpleNamespace(**{**vars(parent.cache),'binding':binding})
    function = FunctionType(parent.make_run.__code__,{**vars(parent),'cache':cache},
        'make_run',parent.make_run.__defaults__)
    return function(*args)


def rank_main(plan,output):
    function = FunctionType(parent.rank_main.__code__,{**vars(parent),'make_run':make_run},'rank_main')
    try:
        result = function(plan,output)
        assert len(prefetch.REPORTS) == 3 and all(r['closed'] and not r['failed'] for r in prefetch.REPORTS)
        return result
    finally:base.write(output/f'rank{os.environ["LOCAL_RANK"]}.raw-prefetch.json',prefetch.REPORTS)


def validate_plan(plan):
    parent.validate_plan(plan)
    assert plan['next_layer_raw_prefetch'] is True
    record = plan['raw_prefetch_closed_operation']
    assert base.sha(record['path']) == record['sha256'] and base.sha(record['receipt_path']) == record['receipt_sha256']
    screen = base.read(record['path'])
    receipt = base.read(record['receipt_path'])
    assert receipt['exit_code'] == 0 and receipt['reason'] == 'completed' and not receipt['timed_out']
    assert screen['complete'] and screen['passed'] and len(screen['ranks']) == 6
    assert {r['rank'] for r in screen['ranks']} == set(range(6))
    for rank in screen['ranks']:
        assert rank['all_raw_bytes_equal'] and rank['checked_bytes'] == 120*6*32*2**20
        assert rank['original_all120_collectives_preserved'] and rank['all_slots_retired']
        assert rank['prefetch']['closed'] and not rank['prefetch']['failed']
        assert rank['prefetch']['launched'] == rank['prefetch']['adopted'] == 118
    source = os.path.abspath(prefetch.__file__)
    assert screen['source_sha256'][source] == plan['source_sha256'][source] == base.sha(source)
    reference = plan['raw_prefetch_control']
    assert base.sha(reference['path']) == reference['sha256']
    control = base.read(reference['path'])
    assert control['all_state_tensor_bytes_equal_control'] and control['total_state_tensors'] == 5280
    return plan


if __name__ == '__main__':
    group2 = parent.parent.group1.group2
    main = FunctionType(group2.main.__code__,{**vars(group2),'rank_main':rank_main,
        'validate_plan':validate_plan,'__file__':__file__},'main')
    main()
