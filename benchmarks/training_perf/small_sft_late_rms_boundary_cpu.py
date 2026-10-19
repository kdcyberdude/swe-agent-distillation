"""Correct the CPU reference graph boundary; precision thresholds stay exact."""
from pathlib import Path

path = Path(__file__).with_name('small_sft_late_outputs_cpu.py')
source = path.read_text()
before = 'test_small_sft_late_outputs.py'
assert source.count(before) == 1
source = source.replace(before, 'test_small_sft_late_rms_native_boundary.py', 1)
before = "scope='CPU owned payload lifetime, selected-row exact restoration, frozen-MLP checkpoint gradient identity, '\n              'mutation rejection and private binding/worker composition. Actual model storage/state identity remains unproved.'"
assert source.count(before) == 1
source = source.replace(before, "scope='CPU FP64 original isolated RMS expression VJP exact with native Function boundary; '\n              'full residual/SAC/packed-root chain exact using that actual graph boundary. Old0.5epsilon literal-graph failure retained; no tolerance relaxation.'", 1)
exec(compile(source, __file__+':late-rms-boundary-tests', 'exec'), globals())
