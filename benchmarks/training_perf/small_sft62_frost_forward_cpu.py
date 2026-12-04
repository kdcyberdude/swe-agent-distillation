"""CPU capture identity and MQA layout tests before vendor GPU compilation."""
from pathlib import Path

source = Path(__file__).with_name('small_sft62_profile_cpu.py').read_text()
before = "str(folder/'test_small_sft62_profile.py'),\n        str(folder/'test_small_sft_compressed_mlp_scratch_profile.py'),"
if source.count(before) != 1:
    raise ValueError('Original bounded CPU suite seam changed')
source = source.replace(before, "str(folder/'test_small_sft62_frost_forward.py'),\n        str(folder/'test_small_sft_sparse_global_capture.py'),", 1).replace(
    'Exact current recipe/cache value-order-restoration plus NVTX phase/command tests; no GPU timing claim',
    'Current all-device RMS recipe capture source plus original registry/gradient restoration, and GQA/MQA BSHD/BHSD layout/statistics identity. No CUDA calls, numerical qualification or performance claim')
exec(compile(source, __file__+':CPU', 'exec'), globals())
