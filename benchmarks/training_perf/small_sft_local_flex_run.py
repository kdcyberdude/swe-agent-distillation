"""Reuse the native model capture worker with the isolated FlexAttention probe."""
from pathlib import Path

path = Path(__file__).with_name('small_sft_flash_repeat_run.py')
source = path.read_text()
before = 'import small_sft_flash_repeat as diagnostic'
assert source.count(before) == 1
source = source.replace(before, 'import small_sft_local_flex as diagnostic', 1)
exec(compile(source, __file__+':local-flex', 'exec'), globals())
