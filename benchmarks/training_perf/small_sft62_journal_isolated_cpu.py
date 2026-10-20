"""Mocked scoped service permission/shutdown/restoration checks; zero network or GPU calls."""
from pathlib import Path

import small_sft62_profile_cpu as original
from small_sft62_sustained_worker import replace_exact

if __name__=='__main__':
    text=replace_exact(Path(original.__file__).read_text(),[
        ("str(folder/'test_small_sft62_profile.py'),\n        str(folder/'test_small_sft_compressed_mlp_scratch_profile.py'),",
         "str(folder/'test_small_sft62_journal_isolated.py'),"),
        ('Exact current recipe/cache value-order-restoration plus NVTX phase/command tests; no GPU timing claim',
         'CPU5 mocked API only: reject missing permission/wrong target without writes; restore backend10 after normal training, training failure and lost disable response. Zero HTTP, service, GPU or model calls. No authorization inferred from tests.')])
    exec(compile(text,__file__+':CPU','exec'),globals())
