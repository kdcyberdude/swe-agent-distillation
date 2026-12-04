"""CPU semantic and exact worker/provider composition proofs for one R14 screen."""
from pathlib import Path

source = Path(__file__).with_name('small_sft62_profile_cpu.py').read_text()
before = "str(folder/'test_small_sft62_profile.py'),\n        str(folder/'test_small_sft_compressed_mlp_scratch_profile.py'),"
after = "str(folder/'test_small_sft62_R14.py'), str(folder/'test_small_sft_selective_schedule.py'),"
if source.count(before) != 1: raise ValueError('Original CPU runner changed')
source = source.replace(before,after,1).replace('Exact current recipe/cache value-order-restoration plus NVTX phase/command tests; no GPU timing claim',
    'Actual14336row CPU transport preserves both documents full outputs and weighted VJPs over two updates and own-first/peer-first schedules. Original selective-cache matching/constructor restoration and exact runner/provider composition retained. No GPU timing claim')
exec(compile(source,__file__+':CPU','exec'),globals())
