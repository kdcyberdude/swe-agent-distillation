"""Original R12288 SFT with independently qualified four-head SM89 VJP batches."""
from pathlib import Path
source=Path(__file__).with_name('small_sft_util50_bank12_run.py').read_text()
before='small_sft_util50_score_workspace.py';assert source.count(before)==1
exec(compile(source.replace(before,'small_sft_util50_head_selected.py',1),__file__+':heads','exec'))
