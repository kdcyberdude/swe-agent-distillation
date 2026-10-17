import torch

from benchmarks.training_perf.large_sft_global_token_stream_probe import mismatches


def test_mismatch_count_spans_multiple_tiles_and_compares_BF16_bits():
    original=torch.zeros((1,4,2053,3),dtype=torch.bfloat16).transpose(1,3)
    actual=original.clone()
    actual[0,0,0,0]=1
    actual[0,1,1024,1]=-0.0
    actual[0,2,2052,2]=float('nan')
    assert mismatches(torch,actual,original)==3
    assert mismatches(torch,actual,actual)==0
