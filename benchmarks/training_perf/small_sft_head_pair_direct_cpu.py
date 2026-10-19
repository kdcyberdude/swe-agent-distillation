"""Bounded CPU proof for direct-IPC binding and operation-probe composition."""
from pathlib import Path

path = Path(__file__).with_name('small_sft_late_outputs_cpu.py')
source = path.read_text()
before = 'test_small_sft_late_outputs.py'
assert source.count(before) == 1
source = source.replace(before, 'test_small_sft_head_pair_direct.py', 1)
before = "scope='CPU owned payload lifetime, selected-row exact restoration, frozen-MLP checkpoint gradient identity, '\n              'mutation rejection and private binding/worker composition. Actual model storage/state identity remains unproved.'"
assert source.count(before) == 1
source = source.replace(before, "scope='CPU direct-IPC constructor/peer binding, original own-first method identity, '\n+              '21sample probe composition and actual raw allocation quota. Reuses separate arithmetic and byte-wire proofs.'", 1)
exec(compile(source, __file__+':head-pair-direct-tests', 'exec'), globals())
