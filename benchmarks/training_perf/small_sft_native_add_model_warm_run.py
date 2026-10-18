"""Same qualified worker with explicitly native instrumented warmup allocation."""
from pathlib import Path

source = Path(__file__).with_name('small_sft_native_add_model_run.py').read_text()
before = 'import small_sft_native_add_model as native_add'
assert source.count(before)==1
source = source.replace(before,'import small_sft_native_add_model_warm as native_add',1)
exec(compile(source,__file__+':worker','exec'))
