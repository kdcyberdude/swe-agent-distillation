"""Both current-only cold17 costs for diagnostic hash sampling; original native controls."""
from pathlib import Path

import small_sft62_gradient_batch_cold as original
from small_sft62_sustained_worker import replace_exact

text=replace_exact(Path(original.__file__).read_text(),[
    ('small_sft62_gradient_batch_counters','small_sft62_gradient_sampling_counters'),
    ('small_sft62_gradient_batch_aux_worker.py','small_sft62_gradient_sampling_aux_worker.py')])
exec(compile(text,__file__+':cold','exec'),globals())
