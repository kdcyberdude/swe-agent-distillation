"""CPU source/permission and stopped-counter-prefix proofs before device sampling."""
from pathlib import Path

source = Path(__file__).with_name('small_sft62_attention_cpu.py').read_text()
before = "str(folder/'test_small_sft62_attention_capture.py'),"
after = "str(folder/'test_small_sft62_all_rms_counters.py'), str(folder/'test_small_sft_counter_prefix.py'),"
assert source.count(before) == 1
source = source.replace(before,after)
source = source.replace('Observer pass-through, immutable copies, lossless KV storage, exact owner restoration and window rejection',
    'Original bounded collector/controller and full hardware-byte/event/energy constraints, existing read-only driver capability and invalid-prefix rejection; no device collection')
exec(compile(source,__file__+':CPU','exec'),globals())
