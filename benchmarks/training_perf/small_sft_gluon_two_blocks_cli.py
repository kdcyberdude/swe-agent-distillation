"""Check the bounded two-block probe and controller parsers without CUDA."""
from pathlib import Path

if __name__=='__main__':
    source = Path(__file__).with_name('small_sft_gluon_shared_n32_cli.py').read_text()
    before = 'small_sft_gluon_shared_n32_'
    assert source.count(before)==1
    source = source.replace(before,'small_sft_gluon_two_blocks_',1)
    exec(compile(source,__file__+':CLI','exec'))
