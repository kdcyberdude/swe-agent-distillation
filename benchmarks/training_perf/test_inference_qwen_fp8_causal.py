from types import SimpleNamespace

import pytest
import torch
from vllm.v1.worker.worker_base import WorkerWrapperBase

from benchmarks.training_perf.inference_qwen_fp8_causal import config, equality, toggle
from benchmarks.training_perf.inference_qwen_fp8_tiles import tile


def test_causal_configuration_retains_sampling_model_and_mtp_and_requires_eager_toggle():
    settings = config({"qwen": {"model": "/original-fp8", "fp8_linear_backend": "triton"}})
    assert settings["enforce_eager"] and settings["enable_prefix_caching"]
    assert settings["async_scheduling"] is True
    assert settings["speculative_config"] == {"method": "mtp", "num_speculative_tokens": 4}
    assert settings["max_model_len"] == 32768 and settings["kv_cache_dtype"] == "auto"
    wrapper = WorkerWrapperBase(rpc_rank=0, global_rank=0)
    wrapper.worker = SimpleNamespace(model_config=SimpleNamespace(enforce_eager=False), fp8_enabled=True)
    with pytest.raises(ValueError, match="without captured CUDA graphs"):
        toggle(wrapper, False)


def test_frozen_causal_gate_requires_identical_tokens_and_logprobs():
    a = [{"token_ids": [1], "logprobs": [{"1": -.1, "2": -2.}]}]
    assert equality(a, a)[0]["passed"]
    b = [{"token_ids": [1], "logprobs": [{"1": -.11, "2": -2.}]}]
    assert not equality(a, b)[0]["passed"]
    b[0]["logprobs"][0]["2"] = float("nan")
    assert not equality(a, b)[0]["passed"]


def test_rpc_toggle_changes_the_underlying_worker_and_does_not_shadow_wrapper(monkeypatch):
    wrapper = WorkerWrapperBase(rpc_rank=0, global_rank=0)
    wrapper.worker = SimpleNamespace(model_config=SimpleNamespace(enforce_eager=True),
        fp8_enabled=True, parallel_config=SimpleNamespace(rank=0),
        fp8_tables={(5120, 17408): {1: tile(16, 32)}})
    wrapper.worker.fp8_configs = lambda *args: ({1: tile(16, 32)} if wrapper.worker.fp8_enabled else None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    for enabled in (False, True, False):
        result = toggle(wrapper, enabled)
        assert wrapper.worker.fp8_enabled is enabled
        assert result["actual_m1_down_tile"] == (tile(16, 32) if enabled else tile(64, 128))
        assert "fp8_enabled" not in wrapper.__dict__
