"""Bounded identity/performance pilot for overlapped root and O transfers."""
from types import FunctionType,SimpleNamespace
import os

try:
    from . import large_sft_attention_output_cache_run as parent
    from . import large_sft_async_cache as pipeline
except ImportError:
    import large_sft_attention_output_cache_run as parent
    import large_sft_async_cache as pipeline

base = parent.base
cache = pipeline.build(parent.parent)


def factory(plan):return cache.wrap_provider(parent.composed.factory(plan))


def make_run(*args):
    root = SimpleNamespace(**{**vars(parent.parent),'scheduler':cache.scheduler})
    function = FunctionType(parent.make_run.__code__,{**vars(parent),'parent':root,
        'cache':cache,'factory':factory},'make_run',parent.make_run.__defaults__)
    return function(*args)


def rank_main(plan,output):
    function = FunctionType(parent.rank_main.__code__,{**vars(parent),'cache':cache,'make_run':make_run},'rank_main')
    try:
        result = function(plan,output)
        assert set(pipeline.MANAGERS) == {0,1,2} and all(m.closed for m in pipeline.MANAGERS.values())
        return result
    finally:base.write(output/f'rank{os.environ["LOCAL_RANK"]}.async-pipeline.json',
        [m.report() for m in pipeline.MANAGERS.values()])


def validate_plan(plan):
    parent.validate_plan(plan)
    assert plan['async_root_and_O_transfers'] is True
    reference = plan['async_cache_control']
    assert base.sha(reference['path']) == reference['sha256']
    result = base.read(reference['path'])
    assert result['all_state_tensor_bytes_equal_control'] and result['total_state_tensors'] == 5280
    assert result['peak_trainer_RSS_GiB'] < 200
    records = plan['async_transfer_closed_screens']
    assert len(records) == 2
    screens = []
    for record in records:
        assert base.sha(record['path']) == record['sha256']
        assert base.sha(record['receipt_path']) == record['receipt_sha256']
        receipt = base.read(record['receipt_path'])
        assert receipt['exit_code'] == 0 and receipt['reason'] == 'completed' and not receipt.get('timed_out')
        screen = base.read(record['path'])
        assert screen['passed'] and len(screen['trials']) == 6
        assert all(t['eight_distinct_roots_all_bits_equal'] for t in screen['trials'])
        assert screen['asynchronous_dependency_gates'] == dict(trials=3,distinct_roots_per_trial=8,
            producer_ready_events=True,source_recorded_on_copy_stream=True,
            copied_buffer_recorded_on_consumer_stream=True,all_copy_streams_joined=True,
            every_retained_event_completed=True)
        source = os.path.abspath(pipeline.__file__)
        assert screen['source_sha256'][source] == plan['source_sha256'][source] == base.sha(source)
        screens.append(screen)
    assert {s['physical_gpu'] for s in screens} == {2,5}
    return plan


if __name__ == '__main__':
    group2 = parent.group1.group2
    main = FunctionType(group2.main.__code__,{**vars(group2),'rank_main':rank_main,
        'validate_plan':validate_plan,'__file__':__file__},'main')
    main()
