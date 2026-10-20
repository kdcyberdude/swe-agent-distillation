"""Original observer/counter/quality semantics with only the primal selected."""
from pathlib import Path

source = Path(__file__).with_name('small_sft62_profile_cpu.py').read_text()
before = "str(folder/'test_small_sft62_profile.py'),\n        str(folder/'test_small_sft_compressed_mlp_scratch_profile.py'),"
if source.count(before) != 1:
    raise ValueError('Original bounded CPU suite seam changed')
source = source.replace(before, "str(folder/'test_small_sft62_frost_composition.py'),\n        str(folder/'test_small_sft62_all_rms_counters.py'),", 1).replace(
    'Exact current recipe/cache value-order-restoration plus NVTX phase/command tests; no GPU timing claim',
    'Original142brackets/2ms timing,10ms five-metric byte/window/energy readers and400-state checks; only primal provider changes. Actual backward source/count joins, auxiliary restoration and cold matched17 producer selection; no GPU timing/numerical/quality claim')
exec(compile(source, __file__+':CPU', 'exec'), globals())
