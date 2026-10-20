"""Original RAM-only cold producer with exact native gradient-validation graph."""
from pathlib import Path

import small_sft62_gradient_batch_aux_worker as original
from small_sft62_sustained_worker import replace_exact

text=replace_exact(Path(original.__file__).read_text(),[
    ('small_sft62_gradient_batch_observed_worker','small_sft62_gradient_sampling_observed_worker')])
exec(compile(text,__file__+':auxiliary','exec'),globals())
