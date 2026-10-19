import pytest

from benchmarks.training_perf import large_sft_marlin_weight_decode_v4 as decoder


def test_all_primary_reference_coordinates_and_grouped_offsets():
    proof=decoder.geometry()
    assert proof['coordinates']==196608 and proof['tiles']==24
    assert proof['grouped_N_and_K_offsets_exact'] and not proof['GPU_stage_or_model_admitted']


def test_format_and_stream_guards_are_preserved_with_exact_128_column_contract():
    changed=decoder.source()
    for before,after in reversed(decoder.SEAMS):changed=changed.replace(after,before,1)
    assert changed==decoder.inspect.getsource(decoder.parent.decode)
    assert decoder.tables is decoder.parent.tables
    with pytest.raises(AssertionError):decoder.decode(None,None,(),n=64,k=64,group_n=128)
