"""Reuse the exclusive six-GPU lease for sequential physical0/2 primal brackets."""
from pathlib import Path

if __name__=='__main__':
    source = Path(__file__).with_name('small_sft_gluon_shared_query_run.py').read_text()
    edits = [
        ('small_sft_gluon_shared_query_probe.py','small_sft_gluon_shared_n32_probe.py'),
        ("'shared_query'","'shared_n32'"),
        ('M32N64 explicit shared-query versus M64N64 native BF16/F32',
         'M64N32 shared-Q QK4x2/PV1x8 versus M64N64 native BF16/F32'),
    ]
    for before,after in edits:
        assert source.count(before)==1,before
        source = source.replace(before,after,1)
    exec(compile(source,__file__+':controller','exec'))
