"""Original six destructive-cleanup guards on the diagnostic-only cohort."""
from pathlib import Path

source = Path(__file__).with_name('test_small_sft_checkpoint_cleanup.py').read_text()
before = 'benchmarks.training_perf.small_sft_checkpoint_cleanup'
assert source.count(before)==1
exec(compile(source.replace(before,'benchmarks.training_perf.small_sft_operator_shapes_cleanup',1),
             __file__+':guards','exec'),globals())
