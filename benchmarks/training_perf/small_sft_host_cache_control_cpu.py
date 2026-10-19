"""Bounded CPU gate for exact diagnostic host cache staging."""
from pathlib import Path

path = Path(__file__).with_name('small_sft_late_outputs_cpu.py')
source = path.read_text()
before = 'test_small_sft_late_outputs.py'
assert source.count(before) == 1
source = source.replace(before, 'test_small_sft_host_cache_control.py', 1)
before = "scope='CPU owned payload lifetime, selected-row exact restoration, frozen-MLP checkpoint gradient identity, '\n              'mutation rejection and private binding/worker composition. Actual model storage/state identity remains unproved.'"
assert source.count(before) == 1
source = source.replace(before, "scope='CPU owning host staging, source/payload mutation and lifetime guards; '\n              'native/sparse output and projection cache exact roundtrips, counters and dispatch owners restore. CUDA memory fit unproved.'", 1)
exec(compile(source, __file__+':host-cache-tests', 'exec'), globals())
