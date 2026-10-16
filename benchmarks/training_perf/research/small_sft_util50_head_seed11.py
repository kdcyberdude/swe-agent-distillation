"""Matched seed11 with the same qualified independent-head grouping."""
from pathlib import Path
source=Path(__file__).with_name('small_sft_util50_bank12_seed11.py').read_text()
before="source=Path(__file__).with_name('small_sft_util50_bank12_run.py').read_text()"
after=before+"\nsource=source.replace('small_sft_util50_score_workspace.py','small_sft_util50_head_selected.py')"
assert source.count(before)==1
exec(compile(source.replace(before,after,1),__file__+':heads','exec'))
