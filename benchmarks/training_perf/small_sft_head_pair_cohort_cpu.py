"""Bounded CPU gate for the three fixed roles and unequal document packet lengths."""
from pathlib import Path

path = Path(__file__).with_name('small_sft_late_outputs_cpu.py')
source = path.read_text()
before = 'test_small_sft_late_outputs.py'
assert source.count(before) == 1
source = source.replace(before, 'test_small_sft_head_pair_cohort.py', 1)
before = "scope='CPU owned payload lifetime, selected-row exact restoration, frozen-MLP checkpoint gradient identity, '\n              'mutation rejection and private binding/worker composition. Actual model storage/state identity remains unproved.'"
assert source.count(before) == 1
source = source.replace(before, "scope='CPU3pairs BF16/F64 full output/gradient identity over3passes, unequalT packets, '\n+              'role/source guards and21sample/global6max probe composition. Separate actual CUDA IPC proofs reused.'", 1)
exec(compile(source, __file__+':cohort-tests', 'exec'), globals())
