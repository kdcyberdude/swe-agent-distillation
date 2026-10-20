"""CPU ownership/full-main composition proof before exact validation graph model use."""
from pathlib import Path

import small_sft62_profile_cpu as original
from small_sft62_sustained_worker import replace_exact

if __name__=='__main__':
    text=replace_exact(Path(original.__file__).read_text(),[
        ("str(folder/'test_small_sft62_profile.py'),\n        str(folder/'test_small_sft_compressed_mlp_scratch_profile.py'),",
         "str(folder/'test_small_sft62_gradient_graph_model.py'),"),
        ('Exact current recipe/cache value-order-restoration plus NVTX phase/command tests; no GPU timing claim',
         'Full inspectable native main owns GraphValidation, original norm sqrt/clip/Adam outside graph; all-six RMS/R12288 recipe/bracket compiles. CPU1 only, exact device replay proven separately; no model/600 claim')])
    exec(compile(text,__file__+':CPU','exec'),globals())
