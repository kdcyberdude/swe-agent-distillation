"""Bounded CPU proofs for local-gradient observation and reversible common weights."""
from pathlib import Path


path = Path(__file__).with_name('small_sft_late_outputs_cpu.py')
source = path.read_text()
before = 'test_small_sft_late_outputs.py'
after = 'test_small_sft_common_point.py'
assert source.count(before) == 1
source = source.replace(before, after, 1)
before = "scope='CPU owned payload lifetime, selected-row exact restoration, frozen-MLP checkpoint gradient identity, '\n              'mutation rejection and private binding/worker composition. Actual model storage/state identity remains unproved.'"
after = "scope='CPU local-hook observation before post-accumulate reduction, canonical owner restoration, '\n              'and exact real SFT/loader source inverses. Actual common-weight native/candidate gradients remain unproved.'"
assert source.count(before) == 1
source = source.replace(before, after, 1)
exec(compile(source, __file__+':common-point-tests', 'exec'), globals())
