"""Bounded CPU gate for current backward peer inputs and forward-context release."""
from pathlib import Path

path = Path(__file__).with_name('small_sft_late_outputs_cpu.py')
source = path.read_text()
before = 'test_small_sft_late_outputs.py'
assert source.count(before) == 1
source = source.replace(before, 'test_small_sft_head_pair_replay.py', 1)
before = "scope='CPU owned payload lifetime, selected-row exact restoration, frozen-MLP checkpoint gradient identity, '\n              'mutation rejection and private binding/worker composition. Actual model storage/state identity remains unproved.'"
assert source.count(before) == 1
source = source.replace(before, "scope='CPUall3pairs BF16/F64 changed replayQKV reach remoteVJP exactly, unequalT and3passes, '\n+              'retainedforwardcontextY/LSEonly,128MiB4packetcap andactualcohort probecomposition.'", 1)
exec(compile(source, __file__+':replay-tests', 'exec'), globals())
