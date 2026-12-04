"""Bounded all-layer weighted-gradient transport check before any model integration."""
from pathlib import Path

import small_sft62_profile_cpu as original
from small_sft62_sustained_worker import replace_exact

if __name__ == '__main__':
    text = replace_exact(Path(original.__file__).read_text(), [
        ("str(folder/'test_small_sft62_profile.py'),\n        str(folder/'test_small_sft_compressed_mlp_scratch_profile.py'),",
         "str(folder/'test_small_sft62_global_quota.py'),"),
        ('Exact current recipe/cache value-order-restoration plus NVTX phase/command tests; no GPU timing claim',
         'Actual32140/32212row two-rank transport over all35layers andtwo updates with weighted436/47target incoming. Full outputs/gradients equal independentFP64 references, both quota workspaces/35persistent input banks retained, forward/backward ownership and closure audited. CPU-only; no GPU/model/accuracy/quality claim')])
    exec(compile(text,__file__+':CPU','exec'),globals())
