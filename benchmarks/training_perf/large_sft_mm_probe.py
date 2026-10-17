"""Actual-input oracle and timing screen for native forward/MM backward."""
from pathlib import Path
from types import FunctionType

try:
    from . import large_sft_capture_oracle_probe as parent
except ImportError:
    import large_sft_capture_oracle_probe as parent


def variant_sources(variant):
    assert variant == 'mm'
    provider = Path(__file__).parent / 'large_sft_mm_attention.py'
    files = (Path(__file__),provider,Path(parent.__file__),provider.with_name('test_large_sft_mm_attention.py'))
    return provider,dict(files={str(p):parent.numeric.sha(p) for p in files},
        candidate_arithmetic='Native forward; separate MM contractions for original batched VJP; unchanged FP64/outlier/semantic policy.')


if __name__ == '__main__':
    main = FunctionType(parent.main.__code__,{**vars(parent),
        'VARIANTS':('mm',),'variant_sources':variant_sources},'main')
    main()
