"""CPU tests for unchanged owner admission and exact failure diagnostics only."""
from pathlib import Path

import small_sft62_profile_cpu as original
from small_sft62_sustained_worker import replace_exact

if __name__=='__main__':
    text=replace_exact(Path(original.__file__).read_text(),[
        ("str(folder/'test_small_sft62_profile.py'),\n        str(folder/'test_small_sft_compressed_mlp_scratch_profile.py'),",
         "str(folder/'test_small_sft62_row_journal_owner.py'),"),
        ('Exact current recipe/cache value-order-restoration plus NVTX phase/command tests; no GPU timing claim',
         'CPU2 exact original owner gate result/error delegation, no extra sample or normal-path writes, failure context records original observed owners/allowed PIDs and actual controller source compiles. Prior nine journal/source/observer CPU proofs and actual full-counter screen remain unchanged.')])
    exec(compile(text,__file__+':CPU','exec'),globals())
