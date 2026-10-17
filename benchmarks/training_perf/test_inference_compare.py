import pytest
import json

from benchmarks.training_perf.inference_compare import compare, quality


def sample(tokens, probabilities):
    return [{"token_ids": tokens, "logprobs": probabilities}]


def test_quality_rejects_changed_topk_despite_matching_greedy_tokens():
    result = quality(sample([1], [{"1": -0.1, "2": -2}]),
                     sample([1], [{"1": -0.2, "3": -2}]))
    assert not result["greedy_tokens_and_topk_sets_identical"]
    assert result["max_common_token_logprob_error"] == pytest.approx(0.1)


def test_quality_does_not_compare_probabilities_after_prefix_divergence():
    result = quality(sample([1], [{"1": -0.1}]), sample([2], [{"1": -0.1}]))
    assert not result["greedy_tokens_and_topk_sets_identical"]
    assert result["max_common_token_logprob_error"] is None


def test_missing_probabilities_are_not_a_quality_pass():
    with pytest.raises(ValueError):
        quality(sample([1], None), sample([1], None))


@pytest.mark.parametrize("probabilities", [[{"1": float("nan")}], [{"1": float("inf")}],
                                         [{"1": -.1}, {"2": -.2}]])
def test_invalid_logprob_records_are_rejected(probabilities):
    with pytest.raises(ValueError):
        quality(sample([1], [{"1": -.1}]), sample([1], probabilities))


@pytest.mark.parametrize("change", ["long_tokens", "logprob_drift", "missing_prompts", "kv_precision", "metrics_sidecar", "prefill_chunk"])
def test_faster_candidate_cannot_pass_with_changed_behavior_or_missing_inputs(tmp_path, change):
    native, candidate = tmp_path / "native", tmp_path / "candidate"
    for directory in (native, candidate):
        directory.mkdir()
        (directory / "provenance.json").write_text(json.dumps({
            "model_config_sha256": "same", "weights": [], "config": {}}))
        (directory / "quality.json").write_text(json.dumps(sample([1], [{"1": -.1}])))
        for name in ("short", "batch", "long", "quality"):
            (directory / f"{name}.prompts.json").write_text('[{"prompt_token_ids": [2, 3]}]')
            if name == "quality":
                continue
            (directory / f"{name}.0.json").write_text(json.dumps({
                "prompt_tokens": 2, "concurrency": 1, "requested_output_tokens": 1,
                "output_tokens": 1, "preemptions": 0,
                "output_tokens_per_second": 1 if directory == native else 2,
                "replies": [{"token_ids": [1]}]}))
    if change == "long_tokens":
        path = candidate / "long.0.json"
        row = json.loads(path.read_text()); row["replies"][0]["token_ids"] = [2]
        path.write_text(json.dumps(row))
    elif change == "logprob_drift":
        (candidate / "quality.json").write_text(json.dumps(sample([1], [{"1": -.11}])))
    elif change == "missing_prompts":
        (candidate / "long.prompts.json").unlink()
        with pytest.raises(FileNotFoundError):
            compare(native, candidate)
        return
    elif change == "metrics_sidecar":
        for directory in (native, candidate):
            (directory / "short.0.metrics.json").write_text('{"before": [], "after": []}')
        report = compare(native, candidate)
        assert report["quality_screen"]["retained_model_screen_passed"]
        assert report["timings"][0]["speedup"] == 2
        return
    elif change == "prefill_chunk":
        for directory, value in ((native, 2048), (candidate, 512)):
            path = directory / "provenance.json"
            row = json.loads(path.read_text())
            row["config"]["max_num_batched_tokens"] = value
            path.write_text(json.dumps(row))
        with pytest.raises(ValueError, match="Precision"):
            compare(native, candidate)
        assert compare(native, candidate, prefill_chunks=(2048, 512))["quality_screen"]["retained_model_screen_passed"]
        with pytest.raises(ValueError, match="declared comparison"):
            compare(native, candidate, prefill_chunks=(2048, 8192))
        row["config"]["kv_cache_dtype"] = "fp8"
        path.write_text(json.dumps(row))
        with pytest.raises(ValueError, match="Precision"):
            compare(native, candidate, prefill_chunks=(2048, 512))
        return
    else:
        path = candidate / "provenance.json"
        row = json.loads(path.read_text())
        row["config"]["kv_cache_dtype"] = "fp8"
        path.write_text(json.dumps(row))
        with pytest.raises(ValueError, match="Precision"):
            compare(native, candidate)
        return
    report = compare(native, candidate)
    assert not report["quality_screen"]["retained_model_screen_passed"]
