"""CPU observer/RAM ownership and both-audit proof guards for validation graph."""
from pathlib import Path

import small_sft62_profile_cpu as original
from small_sft62_sustained_worker import replace_exact

if __name__=='__main__':
    text=replace_exact(Path(original.__file__).read_text(),[
        ("str(folder/'test_small_sft62_profile.py'),\n        str(folder/'test_small_sft_compressed_mlp_scratch_profile.py'),",
         "str(folder/'test_small_sft62_gradient_sampling_counters.py'),"),
        ('Exact current recipe/cache value-order-restoration plus NVTX phase/command tests; no GPU timing claim',
         'CPU2 exact full-observer inverse/RAM producer owner restoration and every training-call and diagnostic hash/null policy rejection. Original counter schema/cadence/guard/400states/average criterion unchanged; no CUDA/counter600 claim')])
    exec(compile(text,__file__+':CPU','exec'),globals())
