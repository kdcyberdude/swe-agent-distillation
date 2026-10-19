"""Bounded CPU gate for native primals and current peer VJP inputs/native Y/LSE."""
from pathlib import Path

path = Path(__file__).with_name('small_sft_late_outputs_cpu.py')
source = path.read_text()
before = 'test_small_sft_late_outputs.py'
assert source.count(before) == 1
source = source.replace(before,'test_small_sft_head_pair_backward.py',1)
before = "scope='CPU owned payload lifetime, selected-row exact restoration, frozen-MLP checkpoint gradient identity, '\n              'mutation rejection and private binding/worker composition. Actual model storage/state identity remains unproved.'"
assert source.count(before) == 1
source = source.replace(before,"scope='CPU3pairBF16F64 nativeownerprimalidentity/nopeerFWD, changedreplayQKV/nativeY-LSE '\n+              'packets/3passes/fullheadgradlayout, testedmodelSAC/lifecycleworker composition. No GPU/modelqualification.'",1)
exec(compile(source,__file__+':backward-only-tests','exec'),globals())
