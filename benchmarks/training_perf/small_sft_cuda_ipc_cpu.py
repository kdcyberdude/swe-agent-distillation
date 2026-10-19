"""Bounded CPU ABI/accounting/lifetime proof before the raw IPC byte canary."""
from pathlib import Path

path = Path(__file__).with_name('small_sft_late_outputs_cpu.py')
source = path.read_text()
before = 'test_small_sft_late_outputs.py'
assert source.count(before) == 1
source = source.replace(before, 'test_small_sft_cuda_ipc.py', 1)
before = "scope='CPU owned payload lifetime, selected-row exact restoration, frozen-MLP checkpoint gradient identity, '\n              'mutation rejection and private binding/worker composition. Actual model storage/state identity remains unproved.'"
assert source.count(before) == 1
source = source.replace(before, "scope='CPU 64byte/byvalue IPC ABI, fullphysicalallocation accounting, peer-close acknowledgement, '\n              'failedimport/close ownership and unpublished-overcap rollback. No real CUDA API or DMA qualification.'", 1)
exec(compile(source, __file__+':cuda-ipc-tests', 'exec'), globals())
