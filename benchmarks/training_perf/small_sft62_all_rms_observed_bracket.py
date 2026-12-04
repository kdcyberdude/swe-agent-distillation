"""Original observed before/RMS/after cost gate with all-six placement."""
from pathlib import Path

import small_sft62_residual_bracket as original


def source():
    text = Path(original.__file__).read_text()
    edits = [('small_sft62_residual_sustained.py','small_sft62_all_rms_sustained.py'),
             ("binding['enabled'] != (rank in (2,3,4))", "binding['enabled'] != True")]
    for before,after in edits:
        if text.count(before) != 1:
            raise ValueError('Original observed bracket seam changed: '+before)
        text = text.replace(before,after,1)
    return text


if __name__ == '__main__':
    exec(compile(source(),__file__+':bracket','exec'),globals())
