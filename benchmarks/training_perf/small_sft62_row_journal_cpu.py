"""CPU source, durable rows, final bytes, full observer and RAM ownership checks."""
from pathlib import Path

import small_sft62_profile_cpu as original
from small_sft62_sustained_worker import replace_exact

if __name__=='__main__':
    text=replace_exact(Path(original.__file__).read_text(),[
        ("str(folder/'test_small_sft62_profile.py'),\n        str(folder/'test_small_sft_compressed_mlp_scratch_profile.py'),",
         "str(folder/'test_small_sft62_row_journal.py'),"),
        ('Exact current recipe/cache value-order-restoration plus NVTX phase/command tests; no GPU timing claim',
         'CPU9 exact source inverse/native math/hash/query preservation, synchronous partial-row persistence/early-stop final bytes, retained actual163row fixture equality, fullobserver/RAM owner restoration, missing-row rejection and actual composed-runner hook-before-global-copy regression. Original full counters and telemetry cadence unchanged; no GPU timing claim.')])
    exec(compile(text,__file__+':CPU','exec'),globals())
