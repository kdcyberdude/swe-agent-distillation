"""Bounded CPU oracle/control proof before the actual local-attention repeat."""
from pathlib import Path


path = Path(__file__).with_name('small_sft_late_outputs_cpu.py')
source = path.read_text()
before = 'test_small_sft_late_outputs.py'
after = 'test_small_sft_flash_repeat.py'
assert source.count(before) == 1
source = source.replace(before, after, 1)
before = "scope='CPU owned payload lifetime, selected-row exact restoration, frozen-MLP checkpoint gradient identity, '\n              'mutation rejection and private binding/worker composition. Actual model storage/state identity remains unproved.'"
after = "scope='CPU full-support FP64 local-attention reference matches dense autograd for representedBF16; '\n              'deterministic flag/warn-only and native packet owners restore. Actual CUDA repeatability remains unproved.'"
assert source.count(before) == 1
source = source.replace(before, after, 1)
exec(compile(source, __file__+':flash-repeat-tests', 'exec'), globals())
