"""Bounded CPU gate for native bracket reuse and failed-transport rejection."""
from pathlib import Path

path = Path(__file__).with_name('small_sft_late_outputs_cpu.py')
source = path.read_text()
before = 'test_small_sft_late_outputs.py'
assert source.count(before) == 1
source = source.replace(before,'test_small_sft_head_pair_model_bracket.py',1)
before = "scope='CPU owned payload lifetime, selected-row exact restoration, frozen-MLP checkpoint gradient identity, '\n              'mutation rejection and private binding/worker composition. Actual model storage/state identity remains unproved.'"
assert source.count(before) == 1
source = source.replace(before,"scope='CPU native bracket source/schema/provenance/cost/trajectory screen preservation and '\n+              'retained actual failed teardown rejects qualification. No new GPU or numerical body.'",1)
exec(compile(source,__file__+':bracket-tests','exec'),globals())
