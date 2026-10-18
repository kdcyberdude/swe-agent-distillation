from benchmarks.training_perf import large_sft_ans_gate_up_direct_records as records
from benchmarks.training_perf import large_sft_ans_gate_up_direct_probe as worker


def test_direct_encoder_keeps_full_input_contract_and_original_native_parent_lifetimes():
    source=records.encode_source()
    assert 'value.numel()%48384 == 0' in source
    assert 'for part in parts[:2]' in source and 'for index in range(2)' in source
    assert 'self.hold((wire,arrays,source,encoded,native,views))' in source
    assert records.Backend.encode.__globals__['layout'] is records.layout
    assert records.Backend.encode.__globals__['FIELDS']==(('gate',21504),('up',21504),('down',5376))


def test_direct_probe_retains_all_same_word_and_bad_record_checks():
    assert worker.run.__code__ is worker.parent.run.__code__
    assert worker.run.__globals__['fields'] is records
    assert worker.run.__globals__['_full_fields']==(('gate',21504),('up',21504),('down',5376))
    assert records.Backend.decode is records.parent.Backend.decode
