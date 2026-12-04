"""Restore real strides and repeated KV; reject errors outside oracle support."""
import torch
import pytest

import small_sft62_attention_probe as probe
import small_sft_flash_repeat as oracle


def test_physical_uuid_maps_to_its_masked_logical_device():
    visible = ','.join(probe.UUIDS[i] for i in (0,2))
    assert probe.device_index(0,visible) == 0
    assert probe.device_index(2,visible) == 1
    with pytest.raises(ValueError,match='leased UUID'):
        probe.device_index(2,probe.UUIDS[0])
    with pytest.raises(ValueError,match='once'):
        probe.device_index(2,visible+','+probe.UUIDS[2])
    assert not torch.cuda.is_initialized()


def test_restore_layout_and_lossless_kv():
    source = torch.randn(1,7,1,4,dtype=torch.bfloat16)
    layouts = [dict(name='K',shape=[1,7,2,4],stride=[56,4,28,1],device='cuda')]
    restored = probe.restore(torch,{'K':source},layouts,'cpu')['K']
    assert restored.stride() == (56,4,28,1)
    assert probe.byte_equal(torch,restored,source.expand_as(restored))
    restored.zero_()
    assert source.count_nonzero() > 0


def test_full_gradient_support_is_checked():
    torch.manual_seed(17)
    q,k,v = [torch.randn(1,7,2,4,dtype=torch.bfloat16)*.2 for _ in range(3)]
    incoming = torch.zeros_like(q)
    incoming[:,5] = .1
    reference = oracle.reference(torch,q,k,v,incoming,window=3)
    gradients = [torch.zeros_like(q,dtype=torch.float64) for _ in range(3)]
    gradients[0][:,5:6] = reference['dQ']
    start,stop = reference['key_range']
    gradients[1][:,start:stop] = reference['dK']
    gradients[2][:,start:stop] = reference['dV']
    assert probe.evaluate(torch,reference,gradients)['passed']
    gradients[2][:,0,0,0] = 1e-20
    report = probe.evaluate(torch,reference,gradients)
    assert not report['passed']
    assert report['gradients']['dV']['outside_reference_support_nonzeros'] == 1
    assert not torch.cuda.is_initialized()
