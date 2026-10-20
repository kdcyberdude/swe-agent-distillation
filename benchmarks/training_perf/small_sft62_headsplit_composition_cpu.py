"""Bounded CPU test of the architecture seam and unchanged full-model recipe."""
from pathlib import Path

import small_sft62_profile_cpu as original
from small_sft62_sustained_worker import replace_exact

if __name__ == '__main__':
    source = replace_exact(Path(original.__file__).read_text(), [
        ("str(folder/'test_small_sft62_profile.py'),\n        str(folder/'test_small_sft_compressed_mlp_scratch_profile.py'),",
         "str(folder/'test_small_sft62_headsplit_attention.py'),"),
        ('Exact current recipe/cache value-order-restoration plus NVTX phase/command tests; no GPU timing claim',
         'Architecture primal selection preserves complete native backward callable/source and canonical compressed storage. Original all-six RMS/R12288 recipe composition retained. No GPU arithmetic/performance claim')])
    exec(compile(source,__file__+':CPU','exec'),globals())
