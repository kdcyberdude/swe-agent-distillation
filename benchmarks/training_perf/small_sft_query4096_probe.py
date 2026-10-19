"""Reuse the retained full-VJP bracket for one bounded query-chunk tradeoff."""
from pathlib import Path

if __name__=='__main__':
    original = Path(__file__).with_name('small_sft_receiver_heads_probe.py').read_text()
    edits = [
        ('assert torch.cuda.get_device_capability()[0]==12',
         'assert torch.cuda.get_device_capability()[0] in (8,12)'),
        ('import small_sft_receiver_heads as receiver','import small_sft_query4096 as receiver'),
        ("assert current.proof['group_heads']==1 and changed.proof['group_heads']==4",
         "assert current.proof['group_heads']==(4 if torch.cuda.get_device_capability()[0]==8 else 1) and changed.proof['group_heads']==(2 if torch.cuda.get_device_capability()[0]==8 else 1)"),
        ('assert current.source==changed.source',
         "assert current.source.replace('group_heads,2048,length','group_heads,4096,length').replace('range(0,length,2048)','range(0,length,4096)').replace('min(start+2048,length)','min(start+4096,length)')==changed.source"),
        ("'receiver_head4'","'query4096'"),
        ('receiver-head4-vjp.py','query4096-vjp.py'),
        ('Receiver head4 versus head1 only; unchanged query2048/score/FP32 accumulation/per-head BF16 casts/full4gradient products and compressed arenas.',
         'Query4096 versus2048; source heads2 versus4 and receiver1 unchanged, score/FP32 accumulation/per-head BF16 casts/full QKDP/dQdKdV and compressed arenas preserved. Extra padded work is overhead.'),
    ]
    source = original
    for before,after in edits:
        assert source.count(before)==1,before
        source = source.replace(before,after,1)
    inverse = source
    for before,after in reversed(edits):inverse = inverse.replace(after,before,1)
    assert inverse==original
    exec(compile(source,__file__+':query-screen','exec'))
