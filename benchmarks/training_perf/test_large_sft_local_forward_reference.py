import torch

from benchmarks.training_perf.large_sft_local_batched_forward_probe import reference_chunk


def test_zero_scores_have_exact_causal_means_and_head_mapping():
    q = torch.zeros(1,32,13,256,dtype=torch.bfloat16)
    k = torch.zeros(1,16,13,256,dtype=torch.bfloat16)
    v = torch.arange(16*13,dtype=torch.bfloat16).reshape(1,16,13,1).expand(-1,-1,-1,256)
    result = reference_chunk(torch,q,k,v,0,13)
    for position in range(13):
        expected = v[0,:,:position+1].double().mean(1)
        assert torch.allclose(result[0,position],expected.repeat_interleave(2,dim=0),atol=1e-12,rtol=0)


def test_window_lower_bound_excludes_old_keys():
    q = torch.zeros(1,32,1030,256,dtype=torch.bfloat16)
    k = torch.zeros(1,16,1030,256,dtype=torch.bfloat16)
    v = torch.arange(1030,dtype=torch.bfloat16).reshape(1,1,1030,1).expand(1,16,-1,256)
    result = reference_chunk(torch,q,k,v,1024,6)
    for offset in range(6):
        position = 1024+offset
        expected = v[0,0,position-1023:position+1].double().mean(0)
        assert torch.allclose(result[0,offset],expected.expand(32,-1),atol=1e-12,rtol=0)
