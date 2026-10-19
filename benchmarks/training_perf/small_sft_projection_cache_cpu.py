"""Bounded native frozen-projector/cache/SAC CPU proof using the existing harness."""
from pathlib import Path


path = Path(__file__).with_name('small_sft_late_outputs_cpu.py')
source = path.read_text()
before = 'test_small_sft_late_outputs.py'
after = 'test_small_sft_projection_cache.py'
assert source.count(before) == 1
source = source.replace(before, after, 1)
before = "scope='CPU owned payload lifetime, selected-row exact restoration, frozen-MLP checkpoint gradient identity, '\n              'mutation rejection and private binding/worker composition. Actual model storage/state identity remains unproved.'"
after = "scope='CPU native frozen-projector forward/backward equality in BF16/F64, full dense VJP product counts, '\n              'SAC/root-packing composition, mutation guards and owner restoration. No actual GPU timing or precision claim.'"
assert source.count(before) == 1
source = source.replace(before, after, 1)
exec(compile(source, __file__+':projection-tests', 'exec'), globals())
