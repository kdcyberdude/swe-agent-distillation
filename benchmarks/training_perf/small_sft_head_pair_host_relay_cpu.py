"""Bounded CPU byte, schedule and event-lifetime proofs before the relay screen."""
from pathlib import Path

path = Path(__file__).with_name('small_sft_late_outputs_cpu.py')
source = path.read_text()
before = 'test_small_sft_late_outputs.py'
assert source.count(before) == 1
source = source.replace(before, 'test_small_sft_head_pair_host_relay.py', 1)
before = "scope='CPU owned payload lifetime, selected-row exact restoration, frozen-MLP checkpoint gradient identity, '\n              'mutation rejection and private binding/worker composition. Actual model storage/state identity remains unproved.'"
assert source.count(before) == 1
source = source.replace(before, "scope='CPU paired3pass BF16/F64 bytes/allheadgradient layout, receiverownfirst schedule, tags, '\n              'pinned slot/event leases andfailure retirement; exactprivateprobe rewrite. Real pinned DMA and GPUcost unproved.'", 1)
exec(compile(source, __file__+':head-pair-host-relay-tests', 'exec'), globals())
