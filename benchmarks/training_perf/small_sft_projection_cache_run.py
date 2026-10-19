"""Current recipe with supported-row roots plus frozen projector replay caching."""
from pathlib import Path


path = Path(__file__).with_name('small_sft_late_outputs_run.py')
source = path.read_text()
before = '''    after = "'../small_sft_late_outputs_cache.py'"'''
after = '''    after = "'../small_sft_projection_cache.py'"'''
assert source.count(before) == 1
source = source.replace(before, after, 1)
exec(compile(source, __file__+':projection-worker', 'exec'), globals())
