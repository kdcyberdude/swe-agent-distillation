"""CPU exact native operation/check proof and explicit null hash sampling semantics."""
from pathlib import Path

import small_sft62_profile_cpu as original
from small_sft62_sustained_worker import replace_exact

if __name__=='__main__':
    text=replace_exact(Path(original.__file__).read_text(),[
        ("str(folder/'test_small_sft62_profile.py'),\n        str(folder/'test_small_sft_compressed_mlp_scratch_profile.py'),",
         "str(folder/'test_small_sft62_gradient_sampling.py'),"),
        ('Exact current recipe/cache value-order-restoration plus NVTX phase/command tests; no GPU timing claim',
         'CPU8 same native norm/count/snapshot/clip/data invariance, missing/NaN/Inf rejection, exact declared SHA256 sampling/null semantics and both full source transforms. Only a diagnostic hash changes, every original training operation/check retained. No GPU/model/600 claim')])
    exec(compile(text,__file__+':CPU','exec'),globals())
