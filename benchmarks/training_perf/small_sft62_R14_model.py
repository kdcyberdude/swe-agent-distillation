"""Qualified all-six residual RMS recipe with a larger frozen MLP peer quota."""
from pathlib import Path
from types import SimpleNamespace

import small_sft62_all_rms_model as original
import small_sft_compressed_mlp_scratch_model_run as parent


def rewrite(source):
    text = parent.rewrite(source)
    before,after = "'../small_sft_compressed_mlp_scratch_cache.py'", "'../small_sft62_R14_cache.py'"
    if text.count(before) != 1: raise ValueError('Exact current compressed MLP cache seam required')
    return text.replace(before,after,1)


def source():
    text = original.source()
    before = 'import small_sft_compressed_mlp_scratch_model_run as parent'
    if text.count(before) != 1: raise ValueError('Original all-RMS model import changed')
    return text.replace(before,'',1)


if __name__ == '__main__':
    exec(compile(source(),__file__+':model','exec'),
         {**globals(),'parent':SimpleNamespace(rewrite=rewrite)})
