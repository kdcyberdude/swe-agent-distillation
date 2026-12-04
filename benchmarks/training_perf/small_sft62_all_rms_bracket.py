"""Prepared original seven-update bracket; same kernels on all six devices."""
from pathlib import Path

import small_sft_residual_rms_model_probe as original


def source():
    text = Path(original.__file__).read_text()
    edits = [('small_sft_residual_rms_model_run.py','small_sft62_all_rms_model.py'),
             ('fused and source','fused')]
    changed = text
    for before,after in edits:
        if before not in changed:
            raise ValueError('Original bracket seam changed: '+before)
        changed = changed.replace(before,after)
    # Model memory caps still use the physical source/fast classification.
    return changed


if __name__ == '__main__':
    exec(compile(source(),__file__+':bracket','exec'),globals())
