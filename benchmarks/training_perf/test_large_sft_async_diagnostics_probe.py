import torch
from benchmarks.training_perf import large_sft_async_diagnostics_probe as probe


def test_independent_cpu_gold_covers_every_snapshot_and_original_bf16_owned_words():
    for rank in range(6):
        rows=probe.gold(torch,rank)
        assert len(rows)==3 and all(row['before_sha256']!=row['after_sha256'] for row in rows)
        assert rows[0]['before_sha256']==rows[1]['before_sha256']
        assert rows[0]['after_sha256']!=rows[1]['after_sha256']
        assert rows[1]['after_sha256']==rows[2]['before_sha256']
        for repetition,row in enumerate(rows):
            assert row['repetition']==repetition
            expected=torch.arange(48,dtype=torch.bfloat16).reshape(6,8)+rank+(4 if repetition==0 else repetition)
            assert torch.equal(row['owned'].view(torch.uint8),expected.view(torch.uint8))
        assert rows[0]['before_sha256']!=probe.gold(torch,(rank+1)%6)[0]['before_sha256']
