"""Bounded exact CPU proof for support-aware frozen RMS replay/VJP."""
from pathlib import Path

path = Path(__file__).with_name('small_sft_late_outputs_cpu.py')
source = path.read_text()
before = 'test_small_sft_late_outputs.py'
assert source.count(before) == 1
source = source.replace(before, 'test_small_sft_late_rms.py', 1)
before = "scope='CPU owned payload lifetime, selected-row exact restoration, frozen-MLP checkpoint gradient identity, '\n              'mutation rejection and private binding/worker composition. Actual model storage/state identity remains unproved.'"
assert source.count(before) == 1
source = source.replace(before, "scope='CPU BF16/F64 full forward and all input gradient identity with packed roots/SAC; '\n              'input/weight mutation guards and100module restoration. CUDA performance and accuracy unproved.'", 1)
exec(compile(source, __file__+':late-rms-tests', 'exec'), globals())
