"""Actual-input wider fused-global VJP qualification."""
from pathlib import Path
from types import FunctionType

try:
    from . import large_sft_capture_oracle_probe as parent
except ImportError:
    import large_sft_capture_oracle_probe as parent


def variant_sources(variant):
    assert variant=='fused_global_wide'
    provider=Path(__file__).parent/'large_sft_fused_global_wide.py'
    files=(Path(__file__),provider,Path(parent.__file__),provider.with_name('large_sft_fused_local_vjp.py'),
           provider.with_name('large_sft_fused_global_vjp.py'))
    return provider,dict(files={str(p):parent.numeric.sha(p) for p in files},
        candidate_arithmetic='Nativeforward; wider32x32/globalD512GQA8 FP32stats/dualBF16 VJP. UnchangedFP64/outlier/semanticlimits.')


if __name__=='__main__':
    main=FunctionType(parent.main.__code__,{**vars(parent),
        'VARIANTS':('fused_global_wide',),'variant_sources':variant_sources},'main')
    main()
