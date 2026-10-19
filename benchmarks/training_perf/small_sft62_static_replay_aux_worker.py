"""Same static replay support in actual FP32 verification and matched17 producers."""
from pathlib import Path

import small_sft62_residual_aux_worker as original

text = Path(original.__file__).read_text()
for before,after in [
    ('small_sft62_residual_observed_worker','small_sft62_static_replay_observed_worker'),
    ('small_sft_residual_rms_binding','small_sft62_all_rms_binding')]:
    if text.count(before) != 1: raise ValueError('Original auxiliary source seam required')
    text = text.replace(before,after,1)
exec(compile(text,__file__+':auxiliary','exec'),globals())
