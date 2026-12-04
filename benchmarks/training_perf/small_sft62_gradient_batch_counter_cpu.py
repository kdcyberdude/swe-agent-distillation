"""CPU proof of validation/observer composition and the explicit600-average acceptance."""
from pathlib import Path

import small_sft62_profile_cpu as original
from small_sft62_sustained_worker import replace_exact

if __name__ == '__main__':
    text = replace_exact(Path(original.__file__).read_text(),[
        ("str(folder/'test_small_sft62_profile.py'),\n        str(folder/'test_small_sft_compressed_mlp_scratch_profile.py'),",
         "str(folder/'test_small_sft62_gradient_batch_counters.py'),"),
        ('Exact current recipe/cache value-order-restoration plus NVTX phase/command tests; no GPU timing claim',
         'Only batched validation differs from all-six RMS observer. Original10ms full-counter/energy/ownership/guard/400state composition retained; actual100gradient identity/call-count proof required. Complete common600 lower average must exceed62, preserve all-minute fields and original numerical policies. CPU-only; no hardware/600 claim')])
    exec(compile(text,__file__+':CPU','exec'),globals())
