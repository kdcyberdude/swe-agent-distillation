"""Retained actual-input qualification of native forward/aligned BMM backward."""
from pathlib import Path
from types import FunctionType

try:
    from . import large_sft_capture_oracle_probe as parent
except ImportError:
    import large_sft_capture_oracle_probe as parent


def variant_sources(variant):
    assert variant == 'aligned'
    provider = Path(__file__).parent / 'large_sft_aligned_attention.py'
    files = (Path(__file__),provider,Path(parent.__file__),provider.with_name('test_large_sft_aligned_attention.py'))
    return provider,dict(files={str(p):parent.numeric.sha(p) for p in files},
        candidate_arithmetic='Nativebyte forward, zero-padded contiguous BMM backward; same predeclared FP64/outlier/semantic policy.')


if __name__ == '__main__':
    main = FunctionType(parent.main.__code__,{**vars(parent),
        'VARIANTS':('aligned',),'variant_sources':variant_sources},'main')
    main()
