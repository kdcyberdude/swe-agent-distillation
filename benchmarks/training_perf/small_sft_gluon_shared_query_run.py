"""Bounded exclusive six-board lease; sequential physical0/2 primal brackets."""
from pathlib import Path


if __name__ == '__main__':
    source = Path(__file__).with_name('small_sft_forward_pipeline_run.py').read_text()
    edits = [
        ('small_sft_forward_pipeline_probe.py','small_sft_gluon_shared_query_probe.py'),
        ("'inner2'","'shared_query'"),
        ("len(row['seconds'])==5","len(row['seconds'])==7 and len(row['wall_seconds'])==7"),
        ('original loop geometry/precision','M32N64 explicit shared-query versus M64N64 native BF16/F32'),
        ('native-before/candidate/native-after5samples','native-before/candidate/native-after7samples'),
    ]
    for before,after in edits:
        if source.count(before)!=1:raise ValueError('Exact existing bounded primal controller required')
        source = source.replace(before,after,1)
    exec(compile(source,__file__+':controller','exec'))
