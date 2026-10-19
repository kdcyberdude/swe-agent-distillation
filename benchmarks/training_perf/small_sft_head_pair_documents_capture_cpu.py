"""Bounded CPU gate for real-document capture composition and export suppression."""
from pathlib import Path

path = Path(__file__).with_name('small_sft_late_outputs_cpu.py')
source = path.read_text()
before = 'test_small_sft_late_outputs.py'
assert source.count(before) == 1
source = source.replace(before, 'test_small_sft_head_pair_documents_capture.py', 1)
before = "scope='CPU owned payload lifetime, selected-row exact restoration, frozen-MLP checkpoint gradient identity, '\n              'mutation rejection and private binding/worker composition. Actual model storage/state identity remains unproved.'"
assert source.count(before) == 1
source = source.replace(before, "scope='CPU all6 native-main capture scopes, current recipe composition, state binary suppression '\n+              'and no provisional projector/root storage binding. Reuses unchanged capture byte/gradient proofs.'", 1)
exec(compile(source, __file__+':documents-capture-tests', 'exec'), globals())
