"""Six GPU O caches leave device room;54 CPU caches stay within host bounds."""
from contextlib import contextmanager
import inspect
from types import FunctionType

try:
    from . import large_sft_persistent_score_delta_run as parent
    from . import large_sft_async_cache_run as upstream
except ImportError:
    import large_sft_persistent_score_delta_run as parent
    import large_sft_async_cache_run as upstream

base = parent.base
LAYERS = tuple(range(54,60))
CPU_LIMIT = 62*upstream.pipeline.arena.SLAB_BYTES


@contextmanager
def placement():
    source = upstream.pipeline.original
    originals = source.GPU_LAYERS,source.CPU_LIMIT,upstream.cache.GPU_LAYERS,upstream.cache.CPU_LIMIT,source.Cache.finish
    original = inspect.getsource(source.Cache.finish)
    before = "self.stats['CPU_layers'] == 48 and self.stats['GPU_layers'] == 12"
    after = "self.stats['CPU_layers'] == 54 and self.stats['GPU_layers'] == 6"
    assert original.count(before) == 1
    changed = original.replace(before,after)
    assert changed.replace(after,before) == original
    namespace = dict(vars(source))
    exec(compile(changed.lstrip(),__file__+':cache_cardinality_inverse','exec'),namespace)
    replacement = namespace['finish']
    source.GPU_LAYERS = upstream.cache.GPU_LAYERS = LAYERS
    source.CPU_LIMIT = upstream.cache.CPU_LIMIT = CPU_LIMIT
    source.Cache.finish = replacement
    try:yield
    finally:
        assert source.GPU_LAYERS is LAYERS and upstream.cache.GPU_LAYERS is LAYERS
        assert source.CPU_LIMIT == upstream.cache.CPU_LIMIT == CPU_LIMIT and source.Cache.finish is replacement
        source.GPU_LAYERS,source.CPU_LIMIT,upstream.cache.GPU_LAYERS,upstream.cache.CPU_LIMIT,source.Cache.finish = originals


def rank_main(plan,output):
    with placement():return parent.rank_main(plan,output)


def validate_plan(plan):
    assert plan['attention_O_GPU_layers'] == list(LAYERS)
    assert plan['attention_O_CPU_limit_bytes'] == CPU_LIMIT
    assert plan['GPU_O_cache_placement'] == 'last6_including_global'
    with placement():parent.validate_plan(plan)
    record = plan['smaller_GPU_cache_control']
    assert base.sha(record['path']) == record['sha256']
    control = base.read(record['path'])
    assert control['all_state_tensor_bytes_equal_control'] and control['total_state_tensors'] == 5280
    assert control['peak_trainer_RSS_GiB'] < 195
    return plan


if __name__ == '__main__':
    group2 = parent.parent.mlp.group1.group2
    main = FunctionType(group2.main.__code__,{**vars(group2),'rank_main':rank_main,
        'validate_plan':validate_plan,'__file__':__file__},'main')
    main()
