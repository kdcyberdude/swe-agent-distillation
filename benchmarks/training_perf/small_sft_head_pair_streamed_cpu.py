"""Bounded CPU proof for source partial-gradient consumption and exact head assembly."""
from pathlib import Path

path = Path(__file__).with_name('small_sft_late_outputs_cpu.py')
source = path.read_text()
before = 'test_small_sft_late_outputs.py'
assert source.count(before) == 1
source = source.replace(before,'test_small_sft_head_pair_streamed.py',1)
before = "scope='CPU owned payload lifetime, selected-row exact restoration, frozen-MLP checkpoint gradient identity, '\n              'mutation rejection and private binding/worker composition. Actual model storage/state identity remains unproved.'"
assert source.count(before) == 1
source = source.replace(before,"scope='CPUBF16F64 weakrefs proveeachpartialgradientdiesbeforethenextnativeconcatenation, '\n+              'exactfullheadvalues/strides andsourceinverse/modelselection; no arithmetic/protocol/precisionchange.'",1)
exec(compile(source,__file__+':streamed-gradient-tests','exec'),globals())
