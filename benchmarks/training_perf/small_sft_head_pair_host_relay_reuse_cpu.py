"""Bounded extra proof of the queued pinned-input reuse race."""
from pathlib import Path

path = Path(__file__).with_name('small_sft_head_pair_host_relay_cpu.py')
source = path.read_text()
before = 'test_small_sft_head_pair_host_relay.py'
assert source.count(before) == 1
source = source.replace(before, 'test_small_sft_head_pair_host_relay_reuse.py', 1)
exec(compile(source, __file__+':queued-reuse-test', 'exec'), globals())
