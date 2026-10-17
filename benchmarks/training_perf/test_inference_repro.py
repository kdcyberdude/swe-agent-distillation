import json

import pytest

from benchmarks.training_perf.inference_repro import compare_outputs


def prepared(tmp_path):
    for index in range(6):
        for phase in ("stock_before", "stock_after"):
            directory = tmp_path / phase / f"gpu{index}"
            directory.mkdir(parents=True)
            (directory / "prompts.json").write_text("[1]")
            (directory / "provenance.json").write_text(json.dumps({
                "weights": [], "model_config_sha256": "same", "versions": {},
                "config": {"dtype": "bfloat16"},
                "CUDA_VISIBLE_DEVICES": str(index), "VLLM_ENABLE_V1_MULTIPROCESSING": "0"}))
            for mode, token in (("single", 1), ("batch", 2)):
                for repeat in range(2):
                    (directory / f"{mode}.{repeat}.json").write_text(json.dumps([
                        {"token_ids": [token], "logprobs": [{str(token): -.1}]}]))


def test_native_drift_is_detected_without_confusing_different_batch_shapes(tmp_path):
    prepared(tmp_path)
    path = tmp_path / "stock_after/gpu2/single.1.json"
    path.write_text('[{"token_ids": [3], "logprobs": [{"3": -0.1}]}]')
    report = compare_outputs(tmp_path, ("stock_before", "stock_after"))
    failures = [key for key, row in report.items() if not row["greedy_tokens_and_topk_sets_identical"]]
    assert failures == ["gpu2/single/stock_after/1"]


def test_unmatched_native_control_cannot_be_interpreted_as_variability(tmp_path):
    prepared(tmp_path)
    (tmp_path / "stock_after/gpu1/prompts.json").write_text("[2]")
    with pytest.raises(ValueError, match="prompt mismatch"):
        compare_outputs(tmp_path, ("stock_before", "stock_after"))


def test_different_profiling_configuration_cannot_establish_native_drift(tmp_path):
    prepared(tmp_path)
    path = tmp_path / "stock_before/gpu0/provenance.json"
    data = json.loads(path.read_text())
    data["config"]["profiler_config"] = {"profiler": "torch", "torch_profiler_dir": "/unused"}
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="configuration mismatch"):
        compare_outputs(tmp_path, ("stock_before", "stock_after"))
