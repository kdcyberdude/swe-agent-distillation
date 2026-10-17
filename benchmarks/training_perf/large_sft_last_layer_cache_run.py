"""Place the twelve GPU O caches in the first twelve backward layers."""
from contextlib import contextmanager
from types import FunctionType

try:
    from . import large_sft_paired_mlp_run as parent
    from . import large_sft_async_cache_run as upstream
except ImportError:
    import large_sft_paired_mlp_run as parent
    import large_sft_async_cache_run as upstream

base = parent.base
LAYERS = tuple(range(48,60))


@contextmanager
def placement():
    source = upstream.pipeline.original
    original,metadata = source.GPU_LAYERS,upstream.cache.GPU_LAYERS
    assert len(original) == len(metadata) == len(LAYERS) == 12
    source.GPU_LAYERS = upstream.cache.GPU_LAYERS = LAYERS
    try:yield
    finally:
        assert source.GPU_LAYERS is LAYERS and upstream.cache.GPU_LAYERS is LAYERS
        source.GPU_LAYERS,upstream.cache.GPU_LAYERS = original,metadata


def rank_main(plan,output):
    with placement():return parent.rank_main(plan,output)


def validate_plan(plan):
    assert plan['attention_O_GPU_layers'] == list(LAYERS)
    assert plan['GPU_O_cache_placement'] == 'last12_including_global'
    with placement():parent.validate_plan(plan)
    record = plan['GPU_O_cache_placement_control']
    assert base.sha(record['path']) == record['sha256']
    control = base.read(record['path'])
    assert control['all_state_tensor_bytes_equal_control'] and control['total_state_tensors'] == 5280
    return plan


if __name__ == '__main__':
    group2 = parent.mlp.group1.group2
    main = FunctionType(group2.main.__code__,{**vars(group2),'rank_main':rank_main,
        'validate_plan':validate_plan,'__file__':__file__},'main')
    main()
