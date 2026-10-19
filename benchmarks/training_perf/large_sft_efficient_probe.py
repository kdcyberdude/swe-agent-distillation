"""Retained actual-input FP64/semantic/timing checks for FP32 efficient attention."""
from pathlib import Path
from types import FunctionType

try:
    from . import large_sft_capture_oracle_probe as parent
except ImportError:
    import large_sft_capture_oracle_probe as parent


def variant_sources(variant):
    assert variant == 'efficient'
    provider = Path(__file__).parent / 'large_sft_efficient_attention.py'
    files = (Path(__file__), provider, Path(parent.__file__),
             provider.with_name('test_large_sft_efficient_attention.py'))
    return provider, dict(files={str(p):parent.numeric.sha(p) for p in files},
        candidate_arithmetic='FP32 ATen efficient attention, causal/sliding window1024, '
        'scale1 and two-head partitions; deterministic key split1; BF16 interface.')


if __name__ == '__main__':
    main = FunctionType(parent.main.__code__,
        {**vars(parent), 'VARIANTS': ('efficient',), 'variant_sources': variant_sources}, 'main')
    main()
