"""Targeted CPU proof of original quality controls and separate norm diagnostics."""
from pathlib import Path

source = Path(__file__).with_name('small_sft62_attention_cpu.py').read_text()
before = "str(folder/'test_small_sft62_attention_capture.py'),"
after = "str(folder/'test_small_sft62_all_rms_quality.py'),"
assert source.count(before) == 1
source = source.replace(before,after)
source = source.replace('Observer pass-through, immutable copies, lossless KV storage, exact owner restoration and window rejection',
    'Original two-seed matched17 quality/cost controls and full norm diagnostics retained; heldout failure remains disqualifying')
exec(compile(source,__file__+':CPU','exec'),globals())
