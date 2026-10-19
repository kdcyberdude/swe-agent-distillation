"""Actual-input qualification of deterministic fused local VJP/native forward."""
from pathlib import Path
from types import FunctionType

try:
    from . import large_sft_capture_oracle_probe as parent
except ImportError:
    import large_sft_capture_oracle_probe as parent


def variant_sources(variant):
    assert variant == 'fused_local_vjp'
    provider = Path(__file__).parent / 'large_sft_fused_local_vjp.py'
    files=(Path(__file__),provider,Path(parent.__file__),provider.with_name('test_large_sft_fused_local_vjp.py'))
    return provider,dict(files={str(p):parent.numeric.sha(p) for p in files},
        candidate_arithmetic='Native forward/global VJP; three-pass deterministic local backward, FP32 statistics and dual-BF16 contractions, no score planes or atomics.')


if __name__ == '__main__':
    main=FunctionType(parent.main.__code__,{**vars(parent),
        'VARIANTS':('fused_local_vjp',),'variant_sources':variant_sources},'main')
    main()
