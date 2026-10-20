"""CPU exact-data/layout/FP64 reduction-order proof before graph device admission."""
from pathlib import Path

import small_sft62_profile_cpu as original
from small_sft62_sustained_worker import replace_exact

if __name__=='__main__':
    text=replace_exact(Path(original.__file__).read_text(),[
        ("str(folder/'test_small_sft62_profile.py'),\n        str(folder/'test_small_sft_compressed_mlp_scratch_profile.py'),",
         "str(folder/'test_small_sft62_gradient_graph.py'),"),
        ('Exact current recipe/cache value-order-restoration plus NVTX phase/command tests; no GPU timing claim',
         'Three static-view/current-value/native-FP64-tree/active-A/nonfinite CPU checks. Graph kernel/replay/capture identity and memory/time require both actual-device probes. No model/600 claim')])
    exec(compile(text,__file__+':CPU','exec'),globals())
