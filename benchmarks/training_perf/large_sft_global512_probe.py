"""Actual-input native-forward/fused-local/global-query512 qualification."""
from pathlib import Path
from types import FunctionType

try:
    from . import large_sft_capture_oracle_probe as parent
except ImportError:
    import large_sft_capture_oracle_probe as parent


def variant_sources(variant):
    assert variant=='fused_local_global512'
    provider=Path(__file__).parent/'large_sft_fused_local_global512.py'
    files=(Path(__file__),provider,Path(parent.__file__),provider.with_name('large_sft_fused_local_vjp.py'),
           provider.with_name('large_sft_joined_pack_attention.py'))
    return provider,dict(files={str(p):parent.numeric.sha(p) for p in files},
        candidate_arithmetic='Nativeforward; fusedlocal VJP; joinedpack globalquery512. All original FP64/outlier/semantic limits retained.')


if __name__=='__main__':
    main=FunctionType(parent.main.__code__,{**vars(parent),
        'VARIANTS':('fused_local_global512',),'variant_sources':variant_sources},'main')
    main()
