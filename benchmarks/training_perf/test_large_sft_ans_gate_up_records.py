import pytest

from benchmarks.training_perf import large_sft_ans_gate_up_records as records
from benchmarks.training_perf import large_sft_ans_gate_up_probe as worker


def test_two_field_layout_retains_alignment_and_natural_counts_without_down():
    row=records.layout(397,[3,17])
    assert row['format']==records.FORMAT and row['bytes']==48 and row['values']==397*43008
    assert [(f['name'],f['offset'],f['bytes']) for f in row['fields']]==[('gate',0,3),('up',16,17)]
    assert [f['values'] for f in row['fields']]==[397*21504]*2
    for args in ((0,[1,1]),(1025,[1,1]),(397,[1]),(397,[1,1,1]),(397,[1,0])):
        with pytest.raises(AssertionError):records.layout(*args)


def test_two_field_decoder_keeps_generation_range_and_native_owner_guards():
    source=records.decode_source()
    assert "packed._version == metadata['packed_version']" in source
    assert 'self.hold((views,arrays,source,decoded,native))' in source
    assert records.Backend.decode.__globals__['FIELDS']==(('gate',21504),('up',21504))
    assert records.Original is records.parent.Backend


def test_gate_up_operation_keeps_actual_word_checks_and_rejects_down():
    source=worker.source()
    assert "cases.append((packed,metadata,['down']))" in source
    assert "(['gate'],['up'],['gate','up'],['up','gate'])" in source
    assert 'torch.equal(decoded[name].view(torch.int16),expected[name].view(torch.int16))' in source
    assert 'invalid_record_controls=6' in source
