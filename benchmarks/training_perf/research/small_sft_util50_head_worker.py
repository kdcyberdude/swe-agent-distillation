"""Unchanged native SFT and 142-bracket observer with the selected head batching."""
from pathlib import Path
source=Path(__file__).with_name('small_sft_util50_projection_2ms_worker.py').read_text()
for before,after in [('small_sft_util50_projection_2ms_controller.py','small_sft_util50_head_controller.py'),
                     ('small_sft_util50_score_workspace.py','small_sft_util50_head_selected.py')]:
    assert source.count(before)==1
    source=source.replace(before,after,1)
exec(compile(source,__file__+':heads','exec'))
