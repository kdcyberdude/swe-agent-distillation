import pytest

from benchmarks.training_perf.inference_qwen import engine_config, reasoning_prompt, mtp_delta, validate_reasoning


def test_native_triton_fallback_preserves_fp8_mtp_and_context():
    spec = {"model": "/original-fp8"}
    native = engine_config(spec, 1, 6)
    fallback = engine_config({**spec, "fp8_linear_backend": "triton"}, 1, 6)
    assert fallback.pop("kernel_config") == {
        "linear_backend_per_quant": {"fp8_block_w8a8": "triton"}}
    assert fallback == native
    assert native["speculative_config"] == {"method": "mtp", "num_speculative_tokens": 4}
    assert native["kv_cache_dtype"] == "auto" and native["max_model_len"] == 32768
    with pytest.raises(ValueError, match="native auto or Triton"):
        engine_config({**spec, "fp8_linear_backend": "emulation"}, 1, 6)
    gdn = engine_config({**spec, "gdn_prefill_backend": "triton"}, 1, 6)
    assert gdn.pop("additional_config") == {"gdn_prefill_backend": "triton"}
    assert gdn == native


def test_prefill_chunk_preserves_mtp_and_context_limits():
    native = engine_config({"model": "/original-fp8"}, 1, 6)
    chunked = engine_config({"model": "/original-fp8", "prefill_chunk_tokens": 512}, 1, 6)
    assert chunked.pop("max_num_batched_tokens") == 512
    native.pop("max_num_batched_tokens")
    assert chunked == native
    with pytest.raises(ValueError, match="declared native prefill"):
        engine_config({"model": "/original-fp8", "prefill_chunk_tokens": 0}, 1, 6)


def test_adaptive_admission_preserves_native_model_configuration():
    native = engine_config({"model": "/original-fp8"}, 1, 6)
    adaptive = engine_config({"model": "/original-fp8", "adaptive_prefill": True}, 1, 6)
    assert adaptive.pop("scheduler_cls") == "inference_scheduler.AdaptivePrefillScheduler"
    assert adaptive == native
    with pytest.raises(ValueError, match="stock model buffers"):
        engine_config({"model": "/original-fp8", "adaptive_prefill": True,
                       "prefill_chunk_tokens": 512}, 1, 6)


def test_qwen_xhigh_reasoning_remains_enabled():
    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            assert messages == [{"role": "user", "content": "question"}]
            assert kwargs["enable_thinking"] is True
            assert kwargs["reasoning_effort"] == "xhigh"
            assert kwargs["preserve_thinking"] is True
            return [1, 2]
    assert reasoning_prompt(Tokenizer(), "question") == [1, 2]


def test_previous_medium_contract_cannot_be_mislabeled_as_xhigh(tmp_path):
    import json
    path = tmp_path / "contract.json"
    contract = dict(fixed=dict(chat_template=dict(enable_thinking=True,
        reasoning_effort="medium", preserve_thinking=True)))
    path.write_text(json.dumps(contract))
    with pytest.raises(ValueError, match="xhigh reasoning contract"):
        validate_reasoning({"qualification_contract": str(path)})
    contract["fixed"]["chat_template"]["reasoning_effort"] = "xhigh"
    path.write_text(json.dumps(contract))
    validate_reasoning({"qualification_contract": str(path)})


def test_mtp_counters_require_real_drafting_and_use_per_sample_deltas():
    draft = "vllm:spec_decode_num_draft_tokens"
    accepted = "vllm:spec_decode_num_accepted_tokens"
    before = [{"name": draft, "value": 100}, {"name": accepted, "value": 90}]
    vector = {"name": "vllm:spec_decode_num_accepted_tokens_per_pos", "values": [40, 30, 20, 10]}
    after = [{"name": draft, "value": 120}, {"name": accepted, "value": 100}, vector]
    assert mtp_delta(before, after)["accepted_fraction"] == .5
    with pytest.raises(ValueError, match="actually draft"):
        mtp_delta(before, before)
    with pytest.raises(ValueError, match="valid acceptance"):
        mtp_delta(before, [{"name": draft, "value": 120}, {"name": accepted, "value": 121}])
    with pytest.raises(ValueError, match="four configured"):
        mtp_delta(before, after[:2])
