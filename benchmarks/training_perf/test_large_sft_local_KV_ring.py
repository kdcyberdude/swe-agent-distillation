import pytest
import torch

from benchmarks.training_perf import large_sft_local_KV_ring as candidate


@pytest.mark.parametrize('total',[1,1024,1025,32212])
def test_two_block_KV_ownership_covers_every_native_local_window_in_both_directions(total):
    tags=candidate.Tags(total)
    for start in range(0,total,1024):
        end=min(total,start+1024);tags.publish(start,end)
        tags.require(max(0,start-1024),end)
    for start in reversed(range(0,total,1024)):
        for block in range(max(0,start-1024),min(total,start+1024),1024):
            tags.publish(block,min(total,block+1024))
        tags.require(max(0,start-1024),min(total,start+1024))
    if total>4096:
        tags.publish(2048,3072);tags.publish(4096,5120)
        with pytest.raises(AssertionError,match='overwritten'):tags.require(2048,3072)


def test_ring_gather_preserves_all_BF16_bits_and_rejects_external_alias_write():
    total=2050;frame=candidate.Frame(torch,total,torch.device('cpu'),None)
    integer=torch.arange(16*total*256,dtype=torch.int32).reshape(1,16,total,256).to(torch.int16)
    integer[:,:,:,0]=-32768;integer[:,:,:,1]=32767
    keys=integer.view(torch.bfloat16);values=integer.bitwise_xor(17).view(torch.bfloat16)
    for start in (0,1024,2048):
        frame.publish(keys[:,:,start:start+1024],values[:,:,start:start+1024],start)
    actual=frame.window(1024,total)
    assert all(torch.equal(a.view(torch.int16),b[:,:,1024:].view(torch.int16))
        for a,b in zip(actual,(keys,values)))
    frame.restore(keys,values,1024)
    assert all(torch.equal(a.view(torch.int16),b[:,:,:2048].view(torch.int16))
        for a,b in zip(frame.window(0,2048),(keys,values)))
    frame.k[:,:,0].zero_()
    with pytest.raises(AssertionError,match='External'):frame.publish(keys[:,:,:1024],values[:,:,:1024],0)


def test_native_VJP_inverse_only_changes_KV_addresses():
    source=candidate.backward_source()
    assert source.replace('(keys[None,:]%RING)*KT','keys[None,:]*KT')==candidate.parent.backward_source()
    compile(candidate.forward_source(),'native gathered key range','exec')
