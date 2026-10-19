"""Targeted CPU observer/producer proofs before any sustained/quality admission."""
from pathlib import Path

source = Path(__file__).with_name('small_sft62_attention_cpu.py').read_text()
before = "str(folder/'test_small_sft62_attention_capture.py'),"
after = "str(folder/'test_small_sft62_all_rms_continuation.py'),"
assert source.count(before) == 1
source = source.replace(before,after)
source = source.replace('Observer pass-through, immutable copies, lossless KV storage, exact owner restoration and window rejection',
    'Original142-bracket observer, originalseed7/11 RAM-only producer selection and exception-safe recipe restoration with all-six RMS placement')
exec(compile(source,__file__+':CPU','exec'),globals())
