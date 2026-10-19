"""Screen full FP32 dP on the source bottleneck before testing receivers."""
from pathlib import Path

if __name__=='__main__':
    original = Path(__file__).with_name('small_sft_receiver_heads_run.py').read_text()
    edits = [
        ('small_sft_receiver_heads_probe.py','small_sft_full_dp_probe.py'),
        ('visible[0]','visible[2]'),
        ('device=0','device=2'),
        ('Isolated receiver head4/head1 complete-VJP native-difference and event/wall brackets on retained dense/sparseT32212, unchanged sourcehead4. Both compressed arenas included in12GiB combined bound. Exact FP32 numerical, other leading-dimension alignments, model memory/time/quality/MFU remain unqualified.',
         'Isolated SM89 full-dP cuBLAS versus current complete-VJP, dense/sparse T32212 seven-sample event/wall brackets. All full DP/dQ/dK/dV products and represented BF16/F32 retained. Extra FP32 workspace plus both compressed arenas charged against12GiB. Native difference is a screen; original FP32 gates required after material weighted saving. No model/quality/MFU claim.'),
    ]
    source = original
    for before,after in edits:
        assert source.count(before)==1,before
        source = source.replace(before,after,1)
    inverse = source
    for before,after in reversed(edits):inverse = inverse.replace(after,before,1)
    assert inverse==original
    exec(compile(source,__file__+':SM89-screen','exec'))
