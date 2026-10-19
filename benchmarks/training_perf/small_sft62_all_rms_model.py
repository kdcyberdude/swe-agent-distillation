"""Original opt-in RMS model worker, extending only the device selection."""
from pathlib import Path

import small_sft_residual_rms_model_run as original


def source():
    text = Path(original.__file__).read_text()
    before = 'import small_sft_residual_rms_binding as residual_rms'
    after = 'import small_sft62_all_rms_binding as residual_rms'
    if text.count(before) != 1:
        raise ValueError('One original binding import required')
    return text.replace(before,after)


if __name__ == '__main__':
    exec(compile(source(),__file__+':worker','exec'),globals())
