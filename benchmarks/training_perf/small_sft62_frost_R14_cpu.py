"""Joint recipe composition plus unchanged full weighted peer-transport VJPs."""
from pathlib import Path

source = Path(__file__).with_name('small_sft62_profile_cpu.py').read_text()
before = "str(folder/'test_small_sft62_profile.py'),\n        str(folder/'test_small_sft_compressed_mlp_scratch_profile.py'),"
if source.count(before) != 1:
    raise ValueError('Original bounded CPU suite seam changed')
source = source.replace(before, "str(folder/'test_small_sft62_frost_R14.py'),\n        str(folder/'test_small_sft62_R14.py'), str(folder/'test_small_sft62_frost_attention.py'),", 1).replace(
    'Exact current recipe/cache value-order-restoration plus NVTX phase/command tests; no GPU timing claim',
    'Joint full-D512 SM120 primal/R14336 worker composition. Original full weighted forward/VJPs and own/source/peer restoration on exact14336-row transport; unchanged backward provider identity. No GPU performance or new numerical claim')
exec(compile(source, __file__+':CPU', 'exec'), globals())
