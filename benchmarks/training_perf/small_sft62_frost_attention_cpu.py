"""Primal-only provider identity and current compressed/RMS composition proof."""
from pathlib import Path

source = Path(__file__).with_name('small_sft62_profile_cpu.py').read_text()
before = "str(folder/'test_small_sft62_profile.py'),\n        str(folder/'test_small_sft_compressed_mlp_scratch_profile.py'),"
if source.count(before) != 1:
    raise ValueError('Original bounded CPU runner seam changed')
source = source.replace(before, "str(folder/'test_small_sft62_frost_attention.py'),\n        str(folder/'test_small_sft62_frost_forward.py'), str(folder/'test_small_sft_gradient_layout.py'),", 1).replace(
    'Exact current recipe/cache value-order-restoration plus NVTX phase/command tests; no GPU timing claim',
    'Only owned primal changes on SM120; original complete backward callable/source and canonical compressed-storage owner preserved. Exact model composition and all-device RMS controls, MQA layout and original VJP geometry tests. No GPU arithmetic/performance claim')
exec(compile(source, __file__+':CPU', 'exec'), globals())
