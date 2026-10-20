"""Original kernel equations and bounded larger-contraction layout geometry."""
from pathlib import Path

source = Path(__file__).with_name('small_sft62_profile_cpu.py').read_text()
before = "str(folder/'test_small_sft62_profile.py'),\n        str(folder/'test_small_sft_compressed_mlp_scratch_profile.py'),"
if source.count(before) != 1:
    raise ValueError('Original CPU suite seam changed')
source = source.replace(before, "str(folder/'test_small_sft62_fullqk_forward.py'),\n        str(folder/'test_small_sft_forward_resources.py'),", 1).replace(
    'Exact current recipe/cache value-order-restoration plus NVTX phase/command tests; no GPU timing claim',
    'Original BF16/F32 native forward equations unchanged; two explicitly bounded full-D512 contraction layouts, original ragged geometry, BF16 output and FP32 natural-log statistics. No GPU timing or numerical claim')
exec(compile(source, __file__+':CPU', 'exec'), globals())
