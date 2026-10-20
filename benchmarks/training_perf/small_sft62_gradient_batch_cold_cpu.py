"""CPU proof of cold-producer source composition and source-owner failure restoration."""
from pathlib import Path

import small_sft62_profile_cpu as original
from small_sft62_sustained_worker import replace_exact

if __name__=='__main__':
    text=replace_exact(Path(original.__file__).read_text(),[
        ("str(folder/'test_small_sft62_profile.py'),\n        str(folder/'test_small_sft_compressed_mlp_scratch_profile.py'),",
         "str(folder/'test_small_sft62_gradient_batch_cold.py'),"),
        ('Exact current recipe/cache value-order-restoration plus NVTX phase/command tests; no GPU timing claim',
         'Cold17 gradient validation producer composes original whole-loop/anonymous state channel, restores shared recipe and RMS owner after CPU failure. No GPU timing or quality claim')])
    exec(compile(text,__file__+':CPU','exec'),globals())
