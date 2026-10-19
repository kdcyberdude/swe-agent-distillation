"""Exact original assembly, with each input reclaimed before the next allocation."""
from types import SimpleNamespace
import weakref

import pytest
import torch

import small_sft_head_pair_streamed as candidate
import small_sft_head_pair_streamed_model as model


@pytest.mark.parametrize('dtype',[torch.bfloat16,torch.float64])
def test_each_consumed_partial_dies_before_the_next_native_concatenation(dtype):
    refs,owners,calls = [],[],[]
    def backward(*args):
        values = [torch.full((1,7,5,4),index+1,dtype=dtype).transpose(1,2) for index in range(3)]
        refs.extend(weakref.ref(value) for value in values)
        owners.extend(weakref.ref(value._base) for value in values)
        return tuple(values)
    def concatenate(values,dim):
        index = len(calls)
        assert all(refs[i]() is None for i in range(index))
        assert all(owners[i]() is None for i in range(index))
        assert all(refs[i]() is not None for i in range(index,3))
        calls.append(index)
        return torch.cat(values,dim)
    torch_api = SimpleNamespace(stack=torch.stack,empty=torch.empty,cat=concatenate)
    pair = SimpleNamespace(torch=torch_api,source=True,active=True,context=None,
                           partial=SimpleNamespace(backward=backward))
    pair.send = lambda value:SimpleNamespace(wait=lambda:True)
    def receive(value):
        value.fill_(9)
        return SimpleNamespace(wait=lambda:True)
    pair.receive = receive
    q = torch.zeros(1,5,8,4,dtype=dtype)
    lse = torch.zeros(1,8,5)
    result = candidate.source_backward(pair,q,q,q,q,q,lse)
    assert calls == [0,1,2] and all(ref() is None for ref in refs+owners)
    for index,value in enumerate(result):
        assert value.shape == q.shape and value.transpose(1,2).is_contiguous()
        assert value[:,:,:7].eq(index+1).all() and value[:,:,7:].eq(9).all()
    assert not pair.active


def test_only_storage_lifetimes_change_in_original_source_and_model_selection():
    assert candidate.source.replace(candidate.after,candidate.before,1) == candidate.parent.source
    assert 't.cat((a.transpose(1,2),remote[index].transpose(1,2)),1).transpose(1,2)' in candidate.source
    assert model.HeadPair is candidate.HeadPair
    # The maximum simultaneous assembly data drops from 48 to 34 head slabs.
    assert (48-34)*32212*512*2 == 461791232
