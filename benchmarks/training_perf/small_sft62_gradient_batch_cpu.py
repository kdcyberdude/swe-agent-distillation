"""Exact validation arithmetic/hash/serialization regression before GPU timing."""
from pathlib import Path

import small_sft62_profile_cpu as original
from small_sft62_sustained_worker import replace_exact

if __name__ == '__main__':
    text = replace_exact(Path(original.__file__).read_text(),[
        ("str(folder/'test_small_sft62_profile.py'),\n        str(folder/'test_small_sft_compressed_mlp_scratch_profile.py'),",
         "str(folder/'test_small_sft62_gradient_batch.py'), str(folder/'test_small_sft62_gradient_batch_model.py'),"),
        ('Exact current recipe/cache value-order-restoration plus NVTX phase/command tests; no GPU timing claim',
         'Original per-gradient norm reductions/sequential FP64 adds, raw hash order, snapshot tensor bytes/contiguity, activeA count and clipping identical across BF16/F32/noncontiguous gradients/trajectory modes; missing/NaN/Inf rejected. Both original loop transforms preserve frozen-base/norm/nonzero/clip/Adam guards. No GPU timing claim')])
    exec(compile(text,__file__+':CPU','exec'),globals())
