"""CPU semantic and exact worker/provider composition proofs for one R14 screen."""
from pathlib import Path

source = Path(__file__).with_name('small_sft62_profile_cpu.py').read_text()
before = "str(folder/'test_small_sft62_profile.py'),\n        str(folder/'test_small_sft_compressed_mlp_scratch_profile.py'),"
after = "str(folder/'test_small_sft62_static_replay.py'), str(folder/'test_small_sft_selective_schedule.py'), str(folder/'test_small_sft_compressed_mlp_scratch.py'),"
if source.count(before) != 1: raise ValueError('Original CPU runner changed')
source = source.replace(before,after,1).replace('Exact current recipe/cache value-order-restoration plus NVTX phase/command tests; no GPU timing claim',
    'Loss-mask replay matches original dynamic selector for zero/sparse incoming, avoids nonzero calls, rejects out-of-support gradients and missed chunks, preserves actual own/peer document positions. Original complete three-product and selective-cache/VJP regressions retained. No GPU timing claim')
exec(compile(source,__file__+':CPU','exec'),globals())
