"""Reuse bounded current-recipe Nsight capture, with device-safe worker annotations."""
from pathlib import Path

source = Path(__file__).with_name('small_sft_compressed_mlp_scratch_nsys.py').read_text()
before = 'small_sft_compressed_mlp_scratch_profile.py'
assert source.count(before)==1
exec(compile(source.replace(before,'small_sft_operator_shapes_profile.py',1),__file__+':nsys','exec'))
