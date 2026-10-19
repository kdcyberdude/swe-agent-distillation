"""One allocation-only successor, retaining the same two source VJP brackets."""
from pathlib import Path

if __name__=='__main__':
    source = Path(__file__).with_name('small_sft_full_dp_run.py').read_text()
    before,after = 'small_sft_full_dp_probe.py','small_sft_full_dp_compressed_probe.py'
    assert source.count(before)==1
    exec(compile(source.replace(before,after,1),__file__+':compressed-dp','exec'))
