"""Every BF16 bit pattern, signed zeros, persistent reuse and guarded overflow."""
import pytest
import torch

from benchmarks.training_perf.small_sft_sparse_wire import CAPACITY,SparseRows


def roundtrip(tensor,sequence=5):
    source = SparseRows(torch,tensor.shape[1],tensor.shape[2],tensor.device)
    target = SparseRows(torch,tensor.shape[1],tensor.shape[2],tensor.device)
    overflow = source.encode(tensor,sequence)
    target.packet.copy_(source.packet)
    actual,valid = target.decode(sequence)
    assert bool(overflow) and bool(valid)
    assert torch.equal(actual.view(torch.int16),tensor.view(torch.int16))
    return source,target


def test_actual_wire_geometry_preserves_every_bf16_bit_pattern():
    tensor = torch.zeros((1,12288,1536),dtype=torch.bfloat16)
    bits = torch.arange(43*1536,dtype=torch.int32).to(torch.int16).reshape(1,43,1536)
    tensor[:,:43].view(torch.int16).copy_(bits)
    source,_ = roundtrip(tensor)
    assert source.packet.numel() == 16+64*8+(12288*1536//8)+64*1536*2
    assert source.packet.numel() < tensor.numel()*tensor.element_size()/10


@pytest.mark.parametrize('rows,width',[(1,5),(73,7),(12288,5)])
def test_signed_zero_padding_and_strided_rows(rows,width):
    tensor = torch.zeros((1,rows*2,width),dtype=torch.bfloat16)[:,::2]
    tensor.view(torch.int16).fill_(-32768)
    tensor[:,0,0] = 2
    tensor[:,-1,-1] = -3
    roundtrip(tensor)


def test_reuse_clears_old_rows_and_rejects_wrong_sequence():
    tensor = torch.zeros((1,73,5),dtype=torch.bfloat16)
    tensor[:,:CAPACITY] = 1
    source,target = roundtrip(tensor)
    tensor.zero_();tensor[:,72,2] = 4
    assert bool(source.encode(tensor,6))
    target.packet.copy_(source.packet)
    actual,valid = target.decode(6)
    assert bool(valid) and torch.equal(actual.view(torch.int16),tensor.view(torch.int16))
    assert not bool(target.decode(5)[1])


def test_overflow_is_reported_before_any_update_can_qualify():
    tensor = torch.ones((1,73,5),dtype=torch.bfloat16)
    source = SparseRows(torch,73,5,'cpu')
    assert not bool(source.encode(tensor,1))


@pytest.mark.parametrize('corruption',['outside','negative','duplicate'])
def test_invalid_indices_are_guarded_without_out_of_bounds_access(corruption):
    tensor = torch.zeros((1,73,5),dtype=torch.bfloat16)
    tensor[:,:3] = 1
    source,target = roundtrip(tensor)
    target.indices[1] = {'outside':99,'negative':-2,'duplicate':0}[corruption]
    _,valid = target.decode(5)
    assert not bool(valid)
