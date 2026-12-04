"""One focused model composition test after all-layer transport accuracy passed."""
from pathlib import Path

import small_sft62_profile_cpu as original
from small_sft62_sustained_worker import replace_exact

if __name__ == '__main__':
    text = replace_exact(Path(original.__file__).read_text(), [
        ("str(folder/'test_small_sft62_profile.py'),\n        str(folder/'test_small_sft_compressed_mlp_scratch_profile.py'),",
         "str(folder/'test_small_sft62_global_quota_model.py'),"),
        ('Exact current recipe/cache value-order-restoration plus NVTX phase/command tests; no GPU timing claim',
         'Exact all-device RMS/current compressed selective cache/SM120-only FROST primal composition plus actual per-layer quota/count/workspace assertions in original complete-model bracket. CPU-only composition proof; independent all35layer/twoupdate FP64 transport receipt reused.')])
    exec(compile(text,__file__+':CPU','exec'),globals())
