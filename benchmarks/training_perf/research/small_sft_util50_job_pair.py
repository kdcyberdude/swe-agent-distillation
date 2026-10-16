"""Matched17 cold-cache BF16 control versus the public balanced BF16 entrypoint."""
from pathlib import Path
source=Path(__file__).with_name('small_sft50_job_pair.py').read_text()
before="('mixed',HERE.parent/'small_sft_mixed_run.py')"
after="('balanced',HERE.parent/'small_sft_bf16_balanced_run.py')"
assert source.count(before)==1;source=source.replace(before,after)
exec(compile(source,__file__,'exec'))
