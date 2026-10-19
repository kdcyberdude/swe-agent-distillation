import pytest

from benchmarks.training_perf import large_sft_fresh_weight_probe as worker


def test_installed_primary_geometry_and_every_scale_storage_word():
    proof=worker.geometry()
    assert proof['all_v3_tile_coordinates_exact'] and proof['all_65536_scale_storage_words_exact']
    assert not proof['GPU_stage_or_model_admitted']


def test_fresh_admission_keeps_parent_limits_and_requires_actual_decoder(monkeypatch):
    calls=[]
    monkeypatch.setattr(worker.parent,'validate_plan',lambda p:calls.append(p))
    monkeypatch.setattr(worker.parent.base,'read',lambda p:dict(all_v3_tile_coordinates_exact=True,grouped_offset_geometry_exact=True))
    plan=dict(Marlin_64x32_decoder_v3=True,fresh_restart=True,marlin_CPU_geometry=dict(path='cpu'),
        tested_decoder_source=dict(path=worker.candidate.__file__,sha256=worker.parent.base.sha(worker.candidate.__file__)),maximum_decode_to_raw_cost_ratio=1.0)
    assert worker.validate_plan(plan) is plan and calls==[plan]
    with pytest.raises(AssertionError):worker.validate_plan({**plan,'tested_decoder_source':dict(path=__file__,sha256='old')})
    with pytest.raises(AssertionError):worker.validate_plan({**plan,'maximum_decode_to_raw_cost_ratio':1.1})


def test_gpu_checks_are_the_original_canary_without_edits():
    assert worker.main.__code__ is worker.parent.main.__code__
    assert worker.main.__globals__['candidate'] is worker.candidate
    assert worker.main.__globals__['validate_plan'] is worker.validate_plan
