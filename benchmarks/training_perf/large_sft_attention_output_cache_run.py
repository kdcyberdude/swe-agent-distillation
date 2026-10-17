"""Two-update cache pilot on the byte-identical shared-root-arena control."""
from contextlib import contextmanager
import os
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_pinned_arena_run as parent
    from . import large_sft_attention_output_cache as cache
except ImportError:
    import large_sft_pinned_arena_run as parent
    import large_sft_attention_output_cache as cache

base = parent.base
composed = parent.parent.parent
native_fusion = composed.parent
heterogeneous = native_fusion.parent
group1 = heterogeneous.parent


def factory(plan):return cache.wrap_provider(composed.factory(plan))


def make_run(plan,bridge,ignored,profile=None):
    def saved_provider(indices):
        provider = group1.saved_provider(indices)
        original = provider.binding
        @contextmanager
        def binding(policy,weights,*,enabled=False):
            with original(policy,weights,enabled=enabled) as stats:
                with cache.binding(policy,weights,plan):yield stats
        provider.binding = binding
        return provider
    selected_group1 = SimpleNamespace(**{**vars(group1),'saved_provider':saved_provider,'scheduler':parent.scheduler})
    selected = SimpleNamespace(**{**vars(heterogeneous),'parent':selected_group1})
    function = FunctionType(native_fusion.make_run.__code__,{**vars(native_fusion),
        'parent':selected,'factory':factory},'make_run',native_fusion.make_run.__defaults__)
    return function(plan,bridge,ignored,profile)


def rank_main(plan,output):
    function = FunctionType(parent.rank_main.__code__,{**vars(parent),'make_run':make_run},'rank_main')
    try:
        result = function(plan,output)
        assert len(cache.REPORTS) == 3 and all(r['closed'] for r in cache.REPORTS)
        path = output/f'rank{os.environ["LOCAL_RANK"]}.SFT600-observer.json'
        observer = base.read(path)
        observer['group_size'] = 1
        base.write(path,observer)
        return result
    finally:base.write(output/f'rank{os.environ["LOCAL_RANK"]}.attention-output-cache.json',cache.REPORTS)


def validate_plan(plan):
    parent.validate_plan(plan)
    assert plan['attention_output_recompute_cache'] is True and plan['warm_recompute_O_bit_check'] is True
    assert plan['attention_O_GPU_layers'] == list(cache.GPU_LAYERS)
    assert plan['attention_O_CPU_limit_bytes'] == cache.CPU_LIMIT
    assert plan['attention_O_GPU_limit_bytes'] == cache.GPU_LIMIT
    reference = plan['attention_cache_capacity_control']
    assert base.sha(reference['path']) == reference['sha256']
    result = base.read(reference['path'])
    assert result['capacity_screen_passed'] and result['all_state_tensor_bytes_equal_control']
    assert result['total_state_tensors'] == 5280 and result['RSS_reduction_GiB'] > 60
    return plan


if __name__ == '__main__':
    original_group2 = group1.group2
    main = FunctionType(original_group2.main.__code__,{**vars(original_group2),'rank_main':rank_main,
        'validate_plan':validate_plan,'__file__':__file__},'main')
    main()
