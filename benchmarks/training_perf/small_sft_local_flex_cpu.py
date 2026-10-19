"""Bounded CPU gate for the local512 deterministic Triton probe."""
from pathlib import Path

path = Path(__file__).with_name('small_sft_late_outputs_cpu.py')
source = path.read_text()
before = 'test_small_sft_late_outputs.py'
assert source.count(before) == 1
source = source.replace(before, 'test_small_sft_local_flex.py', 1)
before = "scope='CPU owned payload lifetime, selected-row exact restoration, frozen-MLP checkpoint gradient identity, '\n              'mutation rejection and private binding/worker composition. Actual model storage/state identity remains unproved.'"
assert source.count(before) == 1
source = source.replace(before, "scope='CPU exact local512 mask boundary and all full VJP products/layout/caller ownership; '\n              'existing FP64 oracle and original ATen observer controls reused. Actual CUDA accuracy/cost unproved.'", 1)
exec(compile(source, __file__+':local-flex-tests', 'exec'), globals())
