import pytest

from benchmarks.training_perf.inference_tool_replay import replay_config, sampling


def test_native_cached_replay_preserves_checkpoints_and_mtp():
    spec = {"qwen": {"model": "/official-fp8", "fp8_linear_backend": "triton",
                     "gdn_prefill_backend": "triton"}}
    for model in ("small", "large", "qwen"):
        config = replay_config(spec, model, 2048)
        assert config["enable_prefix_caching"] and config["max_model_len"] == 32768
        assert config["kv_cache_dtype"] == "auto" and config["dtype"] == "bfloat16"
    assert replay_config(spec, "qwen", 2048)["speculative_config"] == {
        "method": "mtp", "num_speculative_tokens": 4}
    native, chunked = replay_config(spec, "large", 2048), replay_config(spec, "large", 512)
    assert native.pop("max_num_batched_tokens") == 2048
    assert chunked.pop("max_num_batched_tokens") == 512 and native == chunked


def test_natural_sampling_accounts_for_prompt_and_keeps_official_qwen_policy():
    for n in (4096, 20480, 26624, 31744):
        p = sampling(True, n)
        assert n + p["max_tokens"] <= 32768 and p["temperature"] == 1 and p["top_k"] == 20
        assert "ignore_eos" not in p and "min_tokens" not in p
    with pytest.raises(ValueError, match="1024 output tokens"):
        sampling(True, 31745)


def test_memory_and_tile_candidates_change_only_the_declared_worker():
    spec = {"qwen": {"model": "/original-fp8"}}
    for model, kwargs, expected in (("large", {"release_embedding": True},
            "inference_gemma_pp_memory.GemmaPipelineMemoryWorker"),
            ("qwen", {"fp8_tiles": True}, "inference_qwen_fp8_worker.QwenFp8TileWorker")):
        native, candidate = replay_config(spec, model, 2048), replay_config(spec, model, 2048, **kwargs)
        assert candidate.pop("worker_cls") == expected and candidate == native
    with pytest.raises(ValueError, match="Memory-only"):
        replay_config(spec, "small", 2048, release_embedding=True)
    with pytest.raises(ValueError, match="original Qwen"):
        replay_config(spec, "qwen", 512, fp8_tiles=True)
