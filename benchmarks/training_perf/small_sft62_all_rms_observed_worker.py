"""Original142-bracket observer worker using the same RMS operation on all six."""
from pathlib import Path

import small_sft62_residual_observed_worker as original

text = Path(original.__file__).read_text()
before,after = 'small_sft_residual_rms_binding', 'small_sft62_all_rms_binding'
if text.count(before) != 2:
    raise ValueError('Both the recipe and owned binding imports are required')
changed = text.replace(before,after)
if changed.replace(after,before) != text:
    raise ValueError('Original observer source inverse failed')
exec(compile(changed,__file__+':all_six','exec'),globals())
