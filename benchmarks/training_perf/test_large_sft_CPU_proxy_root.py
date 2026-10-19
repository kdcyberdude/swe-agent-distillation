import pytest
import torch

from benchmarks.training_perf import large_sft_stage_encoded_memory_probe as probe


def test_CPU_proxy_explicitly_copies_the_GPU_scale_before_multiplication():
    class GPUScale:
        def __init__(self):self.value=torch.tensor(73.3212);self.copies=0
        def __rmul__(self,value):raise RuntimeError('CPU/CUDA device mismatch')
        def detach(self):return self
        def cpu(self):self.copies+=1;return self.value
    embedding=(torch.arange(64,dtype=torch.float32).reshape(16,4)/64-.5).bfloat16()
    ids=torch.tensor([0,5,15]);scale=GPUScale()
    with pytest.raises(RuntimeError,match='device mismatch'):
        embedding.index_select(0,ids)*scale
    actual=probe.cpu_proxy_root(embedding,ids,scale)
    expected=(embedding.index_select(0,ids)*scale.value.to(torch.bfloat16)).unsqueeze(0)
    assert not torch.equal(expected,(embedding.index_select(0,ids)*scale.value).unsqueeze(0))
    assert scale.copies==1 and actual.device.type=='cpu' and actual.dtype==torch.bfloat16
    assert actual.shape==(1,3,4) and torch.equal(actual.view(torch.int16),expected.view(torch.int16))
