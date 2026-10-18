"""Exclusive six-GPU lease; sequential physical0/2 M32N32W4 primal brackets."""
from pathlib import Path

if __name__=='__main__':
    source = Path(__file__).with_name('small_sft_gluon_shared_n32_run.py').read_text()
    edits = [
        ('small_sft_gluon_shared_n32_probe.py','small_sft_gluon_two_blocks_probe.py'),
        ("'shared_n32'","'two_blocks'"),
        ('M64N32 shared-Q QK4x2/PV1x8 versus M64N64 native BF16/F32',
         'M32N32W4 shared-Q QK2x2/PV1x4 versus M64N64 native BF16/F32'),
    ]
    for before,after in edits:
        assert source.count(before)==1,before
        source = source.replace(before,after,1)
    exec(compile(source,__file__+':controller','exec'))
