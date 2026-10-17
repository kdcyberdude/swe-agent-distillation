import copy

import pytest

from benchmarks.training_perf.inference_qwen_layout import matched_policy


def test_topology_comparison_rejects_mtp_reasoning_and_sampler_changes():
    native = dict(repo="Qwen", revision="pinned", weights=["original"],
                  model_config_sha256="same", versions={},
                  chat_template_kwargs={"reasoning_effort": "medium"},
                  sampling_parameters={"temperature": 1., "seed": 42},
                  config=dict(tensor_parallel_size=1, pipeline_parallel_size=6,
                              speculative_config={"method": "mtp", "num_speculative_tokens": 4},
                              kv_cache_dtype="auto"))
    candidate = copy.deepcopy(native)
    candidate["config"]["pipeline_parallel_size"] = 3
    matched_policy(native, candidate)
    for key, value in (("chat_template_kwargs", {"reasoning_effort": "low"}),
                       ("sampling_parameters", {"temperature": 0., "seed": 42})):
        changed = copy.deepcopy(candidate)
        changed[key] = value
        with pytest.raises(ValueError, match="policy/provenance"):
            matched_policy(native, changed)
    candidate["config"]["speculative_config"]["num_speculative_tokens"] = 2
    with pytest.raises(ValueError, match="MTP k=4"):
        matched_policy(native, candidate)


def test_tp2_requires_nccl_and_exact_topology():
    native = dict(repo="Qwen", revision="pinned", weights=["original"],
                  model_config_sha256="same", versions={}, chat_template_kwargs={},
                  sampling_parameters={}, config=dict(tensor_parallel_size=1,
                  pipeline_parallel_size=6, speculative_config={"method": "mtp", "num_speculative_tokens": 4}))
    candidate = copy.deepcopy(native)
    candidate["config"].update(tensor_parallel_size=2, pipeline_parallel_size=3,
                               disable_custom_all_reduce=True)
    matched_policy(native, candidate, "tp2_nccl")
    candidate["config"]["disable_custom_all_reduce"] = False
    with pytest.raises(ValueError, match="parallel configuration"):
        matched_policy(native, candidate, "tp2_nccl")


def test_prefill_comparison_allows_only_declared_chunk_change():
    native = dict(repo="Qwen", revision="pinned", weights=["original"],
                  model_config_sha256="same", versions={}, chat_template_kwargs={},
                  sampling_parameters={}, config=dict(tensor_parallel_size=1,
                  pipeline_parallel_size=6, max_num_batched_tokens=2048,
                  speculative_config={"method": "mtp", "num_speculative_tokens": 4}))
    candidate = copy.deepcopy(native)
    candidate["config"]["max_num_batched_tokens"] = 512
    matched_policy(native, candidate, "prefill512")
    candidate["config"]["kv_cache_dtype"] = "fp8"
    with pytest.raises(ValueError, match="precision, kernels"):
        matched_policy(native, candidate, "prefill512")
