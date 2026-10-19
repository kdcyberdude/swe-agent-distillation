"""Reuse the tested common-weight worker with reversible diagnostic cache staging."""
from pathlib import Path

path = Path(__file__).with_name('small_sft_common_point_run.py')
source = path.read_text()
edits = [
    ('import small_sft_common_point as shadow', 'import small_sft_host_cache_common_point_binding as shadow'),
    ("'../small_sft_common_point_binding.py'", "'../small_sft_host_cache_common_point_binding.py'"),
]
for before, after in edits:
    assert source.count(before) == 1
    source = source.replace(before, after, 1)
inverse = source
for before, after in reversed(edits):
    inverse = inverse.replace(after, before, 1)
assert inverse == path.read_text()
exec(compile(source, __file__+':host-cache-common-point', 'exec'), globals())
