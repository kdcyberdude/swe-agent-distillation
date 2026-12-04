"""Original142-bracket all-RMS observer plus mask-derived frozen replay support."""
from pathlib import Path

import small_sft62_residual_observed_worker as original

text = Path(original.__file__).read_text()
if text.count('small_sft_residual_rms_binding') != 2:
    raise ValueError('Original all-six RMS binding seams required')
text = text.replace('small_sft_residual_rms_binding','small_sft62_all_rms_binding')
before = '    return parent.replace_exact(_original_source(source), [\n'
after = before+'        ("\'../small_sft_compressed_mlp_scratch_cache.py\'", "\'../small_sft62_static_replay_cache.py\'"),\n'
if text.count(before) != 1: raise ValueError('Original full recipe seam required')
text = text.replace(before,after,1)
exec(compile(text,__file__+':observer','exec'),globals())
