"""CPU oracle and retained-layout regressions before the actual CUDA VJP screen."""
from pathlib import Path

source = Path(__file__).with_name('small_sft62_attention_cpu.py').read_text()
before = "str(folder/'test_small_sft62_attention_capture.py'),"
after = "str(folder/'test_small_sft62_attention_probe.py'), str(folder/'test_small_sft_flash_repeat.py'),"
assert source.count(before) == 1
source = source.replace(before,after)
exec(compile(source,__file__+':CPU','exec'),globals())
