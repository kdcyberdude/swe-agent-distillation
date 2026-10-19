import pytest
import torch

from benchmarks.training_perf import large_sft_token_values as candidate


@pytest.mark.parametrize('tokens',[1024,468])
@pytest.mark.parametrize('fields',[candidate.ROOT,candidate.MLP,candidate.FIELDS])
def test_raw_records_preserve_all_bits_and_contiguous_field_views(tokens,fields):
    generator=torch.Generator().manual_seed(7)
    values={name:torch.randint(-32768,32768,(1,tokens,width),dtype=torch.int16,generator=generator).view(torch.bfloat16)
        for name,width in fields}
    record=candidate.pack(torch,values,fields,tokens)
    restored=candidate.unpack(record,fields,tokens)
    assert record.numel()==sum(v.numel() for v in values.values())
    for name,value in restored.items():
        assert value.is_contiguous() and value.untyped_storage().data_ptr()==record.untyped_storage().data_ptr()
        assert torch.equal(value.view(torch.int16),values[name].view(torch.int16))


def test_field_size_and_incomplete_record_are_rejected():
    with pytest.raises(AssertionError):candidate.unpack(torch.zeros(12),candidate.ROOT,1)
    values={'root':torch.zeros((1,1,5375),dtype=torch.bfloat16),'O':torch.zeros((1,1,5376),dtype=torch.bfloat16)}
    with pytest.raises(AssertionError):candidate.pack(torch,values,candidate.ROOT,1)
