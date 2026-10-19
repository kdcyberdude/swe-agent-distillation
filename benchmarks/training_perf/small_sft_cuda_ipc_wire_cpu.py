"""Bounded CPU routing/credit/lifetime proof before asynchronous GPU transfers."""
from pathlib import Path

path = Path(__file__).with_name('small_sft_late_outputs_cpu.py')
source = path.read_text()
before = 'test_small_sft_late_outputs.py'
assert source.count(before) == 1
source = source.replace(before, 'test_small_sft_cuda_ipc_wire.py', 1)
before = "scope='CPU owned payload lifetime, selected-row exact restoration, frozen-MLP checkpoint gradient identity, '\n              'mutation rejection and private binding/worker composition. Actual model storage/state identity remains unproved.'"
assert source.count(before) == 1
source = source.replace(before, "scope='CPU asynchronous IPC byte routing, queued receive credits, sequence/size rejection, '\n+              'stream lifetimes, later-event drain and peer-close ownership. No real CUDA or performance qualification.'", 1)
exec(compile(source, __file__+':cuda-ipc-wire-tests', 'exec'), globals())
