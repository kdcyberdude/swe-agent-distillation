"""Source-order/load-placement proof before the bounded no-spill GPU screen."""
from pathlib import Path

source = Path(__file__).with_name('small_sft62_profile_cpu.py').read_text()
before = "str(folder/'test_small_sft62_profile.py'),\n        str(folder/'test_small_sft_compressed_mlp_scratch_profile.py'),"
if source.count(before) != 1:
    raise ValueError('Original bounded CPU suite seam changed')
source = source.replace(before, "str(folder/'test_small_sft62_resident_q.py'),", 1).replace(
    'Exact current recipe/cache value-order-restoration plus NVTX phase/command tests; no GPU timing claim',
    'All eight immutable query loads hoisted before native KV loop, original eight BF16/F32 score contractions and order, unchanged causal/PV/output/LSE equations by exact source inverse. Two bounded query-tile geometries. No GPU numerical/performance claim')
exec(compile(source, __file__+':CPU', 'exec'), globals())
