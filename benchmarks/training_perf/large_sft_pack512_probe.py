"""Actual-input oracle and timing screen for the local-dual/query512 sibling."""
from pathlib import Path
from types import FunctionType

try:
    from . import large_sft_capture_oracle_probe as parent
except ImportError:
    import large_sft_capture_oracle_probe as parent


def variant_sources(variant):
    assert variant == 'local_dual_pack512'
    provider = Path(__file__).parent / 'large_sft_local_dual_pack512_attention.py'
    files = [Path(__file__),provider,Path(parent.__file__)]
    files += [provider.with_name(name) for name in ('large_sft_joined_pack_attention.py',
              'large_sft_native_pack_forward.py','large_sft_dual_flash_forward.py')]
    return provider, dict(files={str(p):parent.numeric.sha(p) for p in files},
        candidate_arithmetic='Native global forward; joinedpack query512 backward; local dual forward/query1024 backward.')


if __name__ == '__main__':
    main = FunctionType(parent.main.__code__,{**vars(parent),
        'VARIANTS':('local_dual_pack512',), 'variant_sources':variant_sources},'main')
    main()
