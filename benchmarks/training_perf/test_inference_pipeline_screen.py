import pytest

from benchmarks.training_perf.inference_pipeline_screen import layouts


def test_pipeline_layouts_use_only_the_leased_5090s_and_no_tensor_shards():
    devices = [f"GPU-{i}" for i in range(6)]
    assert layouts(devices) == [
        ("stock_pp6", devices),
        ("pp3_5090", ["GPU-0", "GPU-1", "GPU-5"]),
        ("pp2_5090", ["GPU-0", "GPU-1"])]
    with pytest.raises(ValueError, match="six explicit"):
        layouts(devices + ["GPU-6"])
    with pytest.raises(ValueError, match="six explicit"):
        layouts(["GPU-0"] * 6)
