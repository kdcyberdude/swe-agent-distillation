"""Apply the original six destructive-cleanup regressions to the new cohort."""
from pathlib import Path

source = Path(__file__).with_name('test_small_sft_checkpoint_cleanup.py').read_text()
before = 'benchmarks.training_perf.small_sft_checkpoint_cleanup'
assert source.count(before)==1
exec(compile(source.replace(before,'benchmarks.training_perf.small_sft_native_add_cleanup',1),
             __file__+':guards','exec'),globals())
