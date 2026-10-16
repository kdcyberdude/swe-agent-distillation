"""Strict fine-observed SFT with independent-head VJP batching."""
from pathlib import Path
source=Path(__file__).with_name('small_sft_util50_projection_2ms_controller.py').read_text()
before='small_sft_util50_projection_2ms_worker.py';assert source.count(before)==1
exec(compile(source.replace(before,'small_sft_util50_head_worker.py',1),__file__+':heads','exec'))
