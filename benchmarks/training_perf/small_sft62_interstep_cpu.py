"""CPU exact source inverse and complete host-time partition checks before profiling."""
from pathlib import Path

import small_sft62_profile_cpu as original
from small_sft62_sustained_worker import replace_exact

if __name__=='__main__':
    text=replace_exact(Path(original.__file__).read_text(),[
        ("str(folder/'test_small_sft62_profile.py'),\n        str(folder/'test_small_sft_compressed_mlp_scratch_profile.py'),",
         "str(folder/'test_small_sft62_interstep_profile.py'),"),
        ('Exact current recipe/cache value-order-restoration plus NVTX phase/command tests; no GPU timing claim',
         'CPU2 exact source inverse preserving every native operation andcomplete monotonic gap partition conservation. Hostmarks only, no extraGPU calls/fences/NVML queries; originalbalanced trajectory guards retained, no performance qualification from profiling')])
    exec(compile(text,__file__+':CPU','exec'),globals())
