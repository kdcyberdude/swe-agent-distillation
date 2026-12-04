"""Prepared all-six-device application of the unchanged residual/RMS kernels."""
import inspect

import small_sft_residual_rms_binding as original


def source():
    text = inspect.getsource(original.binding)
    before,after = 'enabled=rank in (2,3,4)', 'enabled=True'
    if text.count(before) != 1:
        raise ValueError('Original rank-selection seam changed')
    changed = text.replace(before,after)
    if changed.replace(after,before,1) != text:
        raise ValueError('Original rank-selection inverse failed')
    return changed


scope = dict(original.binding.__wrapped__.__globals__)
exec(compile(source(),__file__+':all_six','exec'),scope)
binding = scope['binding']
