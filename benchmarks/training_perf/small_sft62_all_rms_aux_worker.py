"""Use the identical all-six RMS recipe in FP32 verification and RAM-only quality."""
from pathlib import Path

import small_sft62_residual_aux_worker as original

text = Path(original.__file__).read_text()
edits = [('small_sft62_residual_observed_worker','small_sft62_all_rms_observed_worker'),
         ('small_sft_residual_rms_binding','small_sft62_all_rms_binding')]
for before,after in edits:
    if text.count(before) != 1:
        raise ValueError('Original auxiliary producer seam changed: '+before)
    text = text.replace(before,after,1)
exec(compile(text,__file__+':auxiliary','exec'),globals())
