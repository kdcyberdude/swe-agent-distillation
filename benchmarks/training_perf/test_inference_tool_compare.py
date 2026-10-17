import json
import pytest

from benchmarks.training_perf import inference_tool_compare as comparison


def test_same_total_tokens_cannot_hide_changed_reply_and_precision_change(tmp_path, monkeypatch):
    summaries = {p: dict(fleet_generation_seconds=2, generated_tokens=54, preemptions=0)
                 for p in ("cold_before", "warm", "cold_after")}
    monkeypatch.setattr(comparison, "readout", lambda *_: dict(model="qwen", summaries=summaries))
    for label in ("stock", "candidate"):
        directory = tmp_path / label / "worker/engine0"
        directory.mkdir(parents=True)
        config = dict(dtype="bfloat16", kv_cache_dtype="auto")
        if label == "candidate":
            config["worker_cls"] = comparison.WORKERS["fp8_tiles"]
        provenance = dict(config=config, **{k: "same" for k in ("data_sha256", "session_ids", "versions",
            "weights", "model_config_sha256", "CUDA_VISIBLE_DEVICES", "VLLM_ENABLE_V1_MULTIPROCESSING")})
        (directory / "provenance.json").write_text(json.dumps(provenance))
        for policy in summaries:
            for turn in range(3):
                replies = [dict(session_id=i, prompt_tokens=26000, sampling_parameters={"seed": 42},
                    token_ids=[1], logprobs=[{"1": -.1}]) for i in range(6)]
                if label == "candidate" and policy == "warm" and turn == 1:
                    replies[0]["token_ids"] = [2]
                (directory / f"{policy}.{turn}.json").write_text(json.dumps(dict(replies=replies)))
    a, b = tmp_path / "stock", tmp_path / "candidate"
    result = comparison.compare(a, b, "fp8_tiles")
    assert result["identical_pairs"] == 53 and not result["frozen_screen_passed"]
    assert not result["performance"]["warm"]["equal_generated_work"]
    p = b / "worker/engine0/provenance.json"
    value = json.loads(p.read_text())
    value["config"]["kv_cache_dtype"] = "fp8"
    p.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="Only the declared worker"):
        comparison.compare(a, b, "fp8_tiles")
    value["config"].pop("worker_cls")
    value["config"]["kv_cache_dtype"] = "auto"
    p.write_text(json.dumps(value))
    assert comparison.compare(a, b, "native_qwen")["identical_pairs"] == 53
