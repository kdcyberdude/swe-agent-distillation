"""Same primal provider in actual FP32 checks and sealed-RAM quality producers."""
from pathlib import Path

import small_sft62_residual_aux_worker as original
from small_sft62_frost_observed_worker import configure_cache

text = Path(original.__file__).read_text()
for before, after in [
    ('small_sft62_residual_observed_worker', 'small_sft62_frost_observed_worker'),
    ('small_sft_residual_rms_binding', 'small_sft62_all_rms_binding')]:
    if text.count(before) != 1:
        raise ValueError('Original auxiliary source seam required')
    text = text.replace(before, after, 1)
if __name__ == '__main__':
    import sys
    configure_cache(sys.argv[sys.argv.index('--output')+1])
exec(compile(text, __file__+':auxiliary', 'exec'), globals())
