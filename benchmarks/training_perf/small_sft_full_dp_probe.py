"""Reuse complete VJP brackets; only full dP moves to a BF16/F32 cuBLAS GEMM."""
from pathlib import Path

if __name__=='__main__':
    original = Path(__file__).with_name('small_sft_receiver_heads_probe.py').read_text()
    edits = [
        ('assert torch.cuda.get_device_capability()[0]==12',
         'assert torch.cuda.get_device_capability()[0] in (8,12)'),
        ('import small_sft_receiver_heads as receiver','import small_sft_full_dp as receiver'),
        ("assert current.proof['group_heads']==1 and changed.proof['group_heads']==4",
         "assert current.proof['group_heads']==changed.proof['group_heads']==(4 if torch.cuda.get_device_capability()[0]==8 else 1)"),
        ('    assert current.source==changed.source\n'
         "    assert current.proof['score_source_sha256']==changed.proof['score_source_sha256']",
         '    assert changed.proof[\'full_dp_cublas\'] and changed.proof[\'full_dp_FP32\']\n'
         '    assert current.source!=changed.source'),
        ("'receiver_head4'","'full_dp'"),
        ('receiver-head4-vjp.py','full-dp-vjp.py'),
        ('Receiver head4 versus head1 only; unchanged query2048/score/FP32 accumulation/per-head BF16 casts/full4gradient products and compressed arenas.',
         'Full dP BF16/F32 cuBLAS before sparse QK replay; original query2048/head4-head1, full DP/dQ/dK/dV, FP32 prefix accumulation/per-head BF16 casts and compressed arenas. One extra FP32 dP workspace is fully charged.'),
    ]
    source = original
    for before,after in edits:
        assert source.count(before)==1,before
        source = source.replace(before,after,1)
    inverse = source
    for before,after in reversed(edits):inverse = inverse.replace(after,before,1)
    assert inverse==original
    exec(compile(source,__file__+':full-dp-screen','exec'))
