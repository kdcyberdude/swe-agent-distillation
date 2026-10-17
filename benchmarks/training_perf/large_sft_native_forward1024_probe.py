"""Actual-input native global query1024 forward qualification."""
from pathlib import Path
from types import FunctionType

try:
    from . import large_sft_capture_oracle_probe as parent
except ImportError:
    import large_sft_capture_oracle_probe as parent


def variant_sources(variant):
    assert variant=='native_forward1024'
    provider=Path(__file__).parent/'large_sft_native_forward1024.py'
    files=(Path(__file__),provider,Path(parent.__file__),provider.with_name('large_sft_fused_local_vjp.py'),
           provider.with_name('large_sft_native_pack_forward.py'))
    return provider,dict(files={str(p):parent.numeric.sha(p) for p in files},
        candidate_arithmetic='NativeBF16/FP32globalFWgeometryquery256->1024 only; noFP16; originalVJPs. UnchangedFP64/outlier/semanticlimits andfullforwardbitdiagnostic.')


if __name__=='__main__':
    main=FunctionType(parent.main.__code__,{**vars(parent),
        'VARIANTS':('native_forward1024',),'variant_sources':variant_sources},'main')
    main()
