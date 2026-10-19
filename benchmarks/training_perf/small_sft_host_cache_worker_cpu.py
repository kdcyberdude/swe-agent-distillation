"""Bounded CPU proof of the diagnostic worker's failure/owner handling."""
from pathlib import Path

path = Path(__file__).with_name('small_sft_late_outputs_cpu.py')
source = path.read_text()
before = 'test_small_sft_late_outputs.py'
assert source.count(before) == 1
source = source.replace(before, 'test_small_sft_host_cache_worker.py', 1)
before = "scope='CPU owned payload lifetime, selected-row exact restoration, frozen-MLP checkpoint gradient identity, '\n              'mutation rejection and private binding/worker composition. Actual model storage/state identity remains unproved.'"
assert source.count(before) == 1
source = source.replace(before, "scope='CPU diagnostic capture owner restoration and truthful partial receipt persist on normal/error paths; '\n              'no CUDA, new model arithmetic or performance claim.'", 1)
exec(compile(source, __file__+':host-cache-worker-tests', 'exec'), globals())
