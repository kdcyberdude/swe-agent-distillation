"""Bounded CPU gate for shared scratch, real SAC replay and model binding ownership."""
from pathlib import Path

path = Path(__file__).with_name('small_sft_late_outputs_cpu.py')
source = path.read_text()
before = 'test_small_sft_late_outputs.py'
assert source.count(before) == 1
source = source.replace(before, 'test_small_sft_head_pair_model.py', 1)
before = "scope='CPU owned payload lifetime, selected-row exact restoration, frozen-MLP checkpoint gradient identity, '\n              'mutation rejection and private binding/worker composition. Actual model storage/state identity remains unproved.'"
assert source.count(before) == 1
source = source.replace(before, "scope='CPUdenseprefix scratch allocation/view/zeroing proof, actualselectivecheckpoint/customop '\n+              '7contexts andnativefullgradidentity acrossupdates/BF16F64, order rejection, schema/delegation andrestoration. No GPU/model-performance proof.'", 1)
exec(compile(source, __file__+':model-tests', 'exec'), globals())
