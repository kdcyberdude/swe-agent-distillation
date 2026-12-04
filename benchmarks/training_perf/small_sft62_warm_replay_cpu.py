"""Four focused warmup-support/architecture/composition regressions before the model screen."""
from pathlib import Path

import small_sft62_profile_cpu as original
from small_sft62_sustained_worker import replace_exact

if __name__ == '__main__':
    text = replace_exact(Path(original.__file__).read_text(), [
        ("str(folder/'test_small_sft62_profile.py'),\n        str(folder/'test_small_sft_compressed_mlp_scratch_profile.py'),",
         "str(folder/'test_small_sft62_warm_replay.py'),"),
        ('Exact current recipe/cache value-order-restoration plus NVTX phase/command tests; no GPU timing claim',
         'Complete60call/all20layer warmup support validation and subsequent unchanged-index replay without scans, bad/incomplete warmup rejection, shared-KV late-row/root-adjoint invariant, exact allRMS/R12288 model composition. Original full three-gradient-GEMM implementation reused. No GPU performance claim')])
    exec(compile(text,__file__+':CPU','exec'),globals())
