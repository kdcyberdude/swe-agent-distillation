"""Actual-input native-forward/direct-Triton-VJP oracle and timing screen."""
from pathlib import Path
from types import FunctionType

try:
    from . import large_sft_capture_oracle_probe as parent
except ImportError:
    import large_sft_capture_oracle_probe as parent


def variant_sources(variant):
    assert variant=='triton_mm'
    provider=Path(__file__).parent/'large_sft_triton_mm_attention.py'
    files=(Path(__file__),provider,Path(parent.__file__),provider.with_name('test_large_sft_triton_mm_attention.py'))
    return provider,dict(files={str(p):parent.numeric.sha(p) for p in files},
        candidate_arithmetic='Native forward; BF16-input/FP32-output Triton32x64x32 contractions; all original FP64/outlier/semantic policies retained.')


if __name__=='__main__':
    main=FunctionType(parent.main.__code__,{**vars(parent),
        'VARIANTS':('triton_mm',),'variant_sources':variant_sources},'main')
    main()
