"""CPU balanced block/statistical decision and full native-loop ownership/marks proof."""
from pathlib import Path

import small_sft62_profile_cpu as original
from small_sft62_sustained_worker import replace_exact

if __name__=='__main__':
    text=replace_exact(Path(original.__file__).read_text(),[
        ("str(folder/'test_small_sft62_profile.py'),\n        str(folder/'test_small_sft_compressed_mlp_scratch_profile.py'),",
         "str(folder/'test_small_sft62_gradient_abba.py'),"),
        ('Exact current recipe/cache value-order-restoration plus NVTX phase/command tests; no GPU timing claim',
         'CPU3 balanced randomized block trend cancellation/all33native norm+activeA checks/declared statistical signal+null/full inspectable native main owner andtwo hostmarks. No GPU/model600 claim')])
    exec(compile(text,__file__+':CPU','exec'),globals())
