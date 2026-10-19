"""Correct only retained readout path aliases; original cost equations unchanged."""
from pathlib import Path

if __name__=='__main__':
    path=Path(__file__).with_name('small_sft_flashinfer_forward_readout.py')
    source=path.read_text()
    before='gluon-private BF16 VO-split-GPU'
    after='flashinfer-single-VO-GPU'
    assert source.count(before)==2
    changed=source.replace(before,after)
    assert changed.replace(after,before)==source
    exec(compile(changed,__file__+':paths','exec'),dict(__name__='__main__',__file__=str(path)))
