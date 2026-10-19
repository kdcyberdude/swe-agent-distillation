"""Bounded CPU source-composition check for a future admitted performance bracket."""
from pathlib import Path

path = Path(__file__).with_name('small_sft_late_outputs_cpu.py')
source = path.read_text()
before = 'test_small_sft_late_outputs.py'
assert source.count(before) == 1
source = source.replace(before,'test_small_sft_head_pair_streamed_bracket.py',1)
before = "scope='CPU owned payload lifetime, selected-row exact restoration, frozen-MLP checkpoint gradient identity, '\n              'mutation rejection and private binding/worker composition. Actual model storage/state identity remains unproved.'"
assert source.count(before) == 1
source = source.replace(before,"scope='CPU futurebracket candidate-worker/native-control/provenance/cost/trajectory sourcecomposition '\n+              'andbackward-only3send1recv accounting; noGPUadmission or performancequalification.'",1)
exec(compile(source,__file__+':streamed-bracket-check','exec'),globals())
