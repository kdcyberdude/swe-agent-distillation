"""Actual-input global-only FP16-forward qualification with unchanged VJPs."""
from pathlib import Path
from types import FunctionType

try:
    from . import large_sft_capture_oracle_probe as parent
except ImportError:
    import large_sft_capture_oracle_probe as parent


def variant_sources(variant):
    assert variant=='global_fp16_forward'
    provider=Path(__file__).parent/'large_sft_global_fp16_forward.py'
    files=(Path(__file__),provider,Path(parent.__file__),provider.with_name('large_sft_fused_local_vjp.py'),
           provider.with_name('large_sft_fused_fp16_forward_attention.py'))
    return provider,dict(files={str(p):parent.numeric.sha(p) for p in files},
        candidate_arithmetic='Global-only FP16fusedFW; originallocalFW andqualifiedVJPs; originalFP64/outlier/semanticlimits. FullFWbyteidentity isdiagnostic, changedFWisexplicit.')


if __name__=='__main__':
    main=FunctionType(parent.main.__code__,{**vars(parent),
        'VARIANTS':('global_fp16_forward',),'variant_sources':variant_sources},'main')
    main()
