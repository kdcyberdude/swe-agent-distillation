"""Reuse the bounded storage test runner for the separate checkpoint-root proof."""
from pathlib import Path


path = Path(__file__).with_name('small_sft_late_outputs_cpu.py')
source = path.read_text()
before = 'test_small_sft_late_outputs.py'
after = 'test_small_sft_late_roots.py'
assert source.count(before) == 1
source = source.replace(before, after, 1)
before = "scope='CPU owned payload lifetime, selected-row exact restoration, frozen-MLP checkpoint gradient identity, '\n              'mutation rejection and private binding/worker composition. Actual model storage/state identity remains unproved.'"
after = "scope='CPU installed-Torch input saver interception, no full-root retention, mutation guards, '\n              'cached-global full-VJP gradient identity and post-context installation/restoration. Actual model root packing remains unproved.'"
assert source.count(before) == 1
source = source.replace(before, after, 1)
exec(compile(source, __file__+':roots-tests', 'exec'), globals())
